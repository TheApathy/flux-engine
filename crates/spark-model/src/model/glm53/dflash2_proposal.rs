// SPDX-License-Identifier: AGPL-3.0-only
//! Shared proposal with explicit committed-projection and cache policies.

use super::super::ffn_graph::{Binding, GraphIo, with_failure_owner};
use super::*;

struct ProposalGraphIo<'a, F> {
    gpu: &'a dyn GpuBackend,
    body: Option<F>,
}

impl<F> GraphIo for ProposalGraphIo<'_, F>
where
    F: FnOnce() -> Result<()>,
{
    fn dispatch(&mut self) -> std::result::Result<(), String> {
        let body = self
            .body
            .take()
            .ok_or_else(|| "DFlash2 proposal graph body already consumed".to_string())?;
        body().map_err(|e| format!("{e:#}"))
    }
    fn begin(&mut self, stream: u64) -> std::result::Result<(), String> {
        self.gpu.begin_capture(stream).map_err(|e| format!("{e:#}"))
    }
    fn end(&mut self, stream: u64) -> std::result::Result<u64, String> {
        self.gpu
            .end_capture(stream)
            .map(|g| g.0)
            .map_err(|e| format!("{e:#}"))
    }
    fn launch(&mut self, graph: u64, stream: u64) -> std::result::Result<(), String> {
        self.gpu
            .launch_graph(GraphHandle(graph), stream)
            .map_err(|e| format!("{e:#}"))
    }
    fn synchronize(&mut self, stream: u64) -> std::result::Result<(), String> {
        self.gpu.synchronize(stream).map_err(|e| format!("{e:#}"))
    }
    fn destroy(&mut self, graph: u64) -> std::result::Result<(), String> {
        self.gpu
            .destroy_graph(GraphHandle(graph))
            .map_err(|e| format!("{e:#}"))
    }
}

impl Glm53Dflash2Runtime {
    pub(super) fn enqueue_proposal(
        &self,
        target: &Glm53Exl3Model,
        anchor: u32,
        stream: u64,
        prefix: Option<&mut KvPrefix>,
        observer: Option<&mut dyn Glm53Dflash2ProbeObserver>,
    ) -> Result<(GgmlIqBuffer, GgmlIqBuffer)> {
        self.enqueue_proposal_with_projection(
            target,
            anchor,
            stream,
            prefix,
            observer,
            CommittedProjection::Original,
        )
    }

    pub(super) fn enqueue_proposal_with_projection(
        &self,
        target: &Glm53Exl3Model,
        anchor: u32,
        stream: u64,
        mut prefix: Option<&mut KvPrefix>,
        mut observer: Option<&mut dyn Glm53Dflash2ProbeObserver>,
        projection: CommittedProjection,
    ) -> Result<(GgmlIqBuffer, GgmlIqBuffer)> {
        ensure!(
            self.context_tokens > 0 && target.position() == self.context_tokens,
            "GLM DFlash2 requires every completed target capture in order"
        );
        let gpu = target.gpu();
        let p = self.plan;
        let stream_a = self.region(p.stream_a);
        let stream_b = self.region(p.stream_b);
        let projected = self.region(p.projected_target);
        let query = self.region(p.query);
        let key = self.region(p.key);
        let value = self.region(p.value);
        let attention = self.region(p.attention);

        let head_rows = self.effective_head_rows(None, observer.is_some());
        let graph_binding = Binding {
            stream,
            owners: [self.arena.0, self.head_input_f16.0, target.logits_ptr().0],
        };
        let use_graphs = if self.proposal_graphs_enabled
            && observer.is_none()
            && stream != 0
            && self.weights.layers.len() == PROPOSAL_BODY_SLOTS
            && !gpu.stream_is_capturing(stream)
        {
            let cache = self
                .proposal_graphs
                .lock()
                .map_err(|_| anyhow::anyhow!("GLM DFlash2 proposal graph mutex poisoned"))?;
            ensure!(
                !cache.is_poisoned(),
                "GLM DFlash2 proposal graph cache is poisoned; reset required"
            );
            cache.matches_or_unclaimed(graph_binding)
        } else {
            false
        };

        let attn_plan = attention_plan(self.context_tokens, target.position())?;
        let conv_plan = crate::layers::ops::Glm53Dflash2ConvPlan::new(1, 8, 4096, 16, 2)?;

        if use_graphs {
            let row_bytes = HIDDEN as usize * 2;
            target.embed_dflash_tokens(&[anchor], exact(stream_a.ptr, row_bytes), stream)?;
            self.execute_proposal_graph_slot(target, 0, graph_binding, || {
                let mask =
                    [self.weights.config.dflash_config.mask_token_id; (QUERY_TOKENS - 1) as usize];
                let mask_dst = exact(
                    DevicePtr(stream_a.ptr.0 + row_bytes as u64),
                    (QUERY_TOKENS as usize - 1) * row_bytes,
                );
                target.embed_dflash_tokens(&mask, mask_dst, stream)?;
                self.enqueue_layer_pre_attention(gpu, 0, &self.weights.layers[0], conv_plan, stream)
            })?;
        } else {
            let mut input =
                [self.weights.config.dflash_config.mask_token_id; QUERY_TOKENS as usize];
            input[0] = anchor;
            target.embed_dflash_tokens(&input, stream_a, stream)?;
        }

        let num_layers = self.weights.layers.len();
        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            if !use_graphs {
                self.enqueue_layer_pre_attention(gpu, layer_index, layer, conv_plan, stream)?;
            }
            if let Some(prefix) = prefix.as_deref_mut() {
                self.enqueue_cached_attention(prefix, layer_index, gpu, stream, projection)?;
            } else {
                projection.project_committed(
                    gpu,
                    projected,
                    &layer.k_proj,
                    key,
                    self.context_tokens,
                    stream,
                )?;
                projection.project_committed(
                    gpu,
                    projected,
                    &layer.v_proj,
                    value,
                    self.context_tokens,
                    stream,
                )?;
                let target_kv = attn_plan.target_kv_bytes;
                dense(
                    stream_b.ptr,
                    layer.k_proj.weight,
                    DevicePtr(key.ptr.0 + target_kv as u64),
                    8,
                    KV_WIDTH,
                    HIDDEN,
                    stream,
                )?;
                dense(
                    stream_b.ptr,
                    layer.v_proj.weight,
                    DevicePtr(value.ptr.0 + target_kv as u64),
                    8,
                    KV_WIDTH,
                    HIDDEN,
                    stream,
                )?;
                let (k_cache, v_cache) = self.kv[layer_index];
                self.attention.execute(
                    gpu,
                    attn_plan,
                    Glm53Dflash2AttentionBuffers {
                        q_noise_bf16: query,
                        target_tail_k_bf16: exact(key.ptr, attn_plan.target_kv_bytes),
                        target_tail_v_bf16: exact(value.ptr, attn_plan.target_kv_bytes),
                        noise_k_bf16: exact(
                            DevicePtr(key.ptr.0 + target_kv as u64),
                            attn_plan.noise_kv_bytes,
                        ),
                        noise_v_bf16: exact(
                            DevicePtr(value.ptr.0 + target_kv as u64),
                            attn_plan.noise_kv_bytes,
                        ),
                        output_bf16: attention,
                        q_norm_weight_bf16: exact(layer.q_norm.weight, attn_plan.norm_weight_bytes),
                        k_norm_weight_bf16: exact(layer.k_norm.weight, attn_plan.norm_weight_bytes),
                        target_slots_i64: exact(self.target_slots, attn_plan.target_slots_bytes),
                        noise_slots_i64: exact(self.noise_slots, attn_plan.noise_slots_bytes),
                        block_tables_u32: exact(self.block_table, attn_plan.block_tables_bytes),
                        k_cache_bf16: exact(k_cache, attn_plan.cache_pool_bytes),
                        v_cache_bf16: exact(v_cache, attn_plan.cache_pool_bytes),
                    },
                    stream,
                )?;
            }
            if let Some(observer) = observer.as_mut() {
                self.observe_layer(*observer, layer_index, gpu, stream)?;
            }
            if use_graphs {
                let slot = layer_index + 1;
                if layer_index + 1 < num_layers {
                    let next_layer = &self.weights.layers[layer_index + 1];
                    self.execute_proposal_graph_slot(target, slot, graph_binding, || {
                        self.enqueue_layer_post_attention_and_mlp(
                            gpu,
                            layer_index,
                            layer,
                            conv_plan,
                            stream,
                        )?;
                        self.enqueue_layer_pre_attention(
                            gpu,
                            layer_index + 1,
                            next_layer,
                            conv_plan,
                            stream,
                        )
                    })?;
                } else {
                    let tail_slot = PROPOSAL_BODY_SLOTS + (head_rows as usize - 1);
                    self.execute_proposal_graph_slot(target, tail_slot, graph_binding, || {
                        self.enqueue_layer_post_attention_and_mlp(
                            gpu,
                            layer_index,
                            layer,
                            conv_plan,
                            stream,
                        )?;
                        let _ = self.enqueue_tail(gpu, head_rows, stream, None)?;
                        Ok(())
                    })?;
                }
            } else {
                self.enqueue_layer_post_attention_and_mlp(
                    gpu,
                    layer_index,
                    layer,
                    conv_plan,
                    stream,
                )?;
            }
        }

        if use_graphs {
            let selector_plan = Glm53Dflash2SelectorPlan::new(
                1,
                head_rows,
                256,
                16,
                154_880,
                154_880,
                self.weights.config.dflash_config.mask_token_id,
            )?;
            let path = self.prefix(p.chosen_ids, selector_plan.path_bytes);
            let selector_status = self.prefix(p.selector_status, selector_plan.status_bytes);
            Ok((path, selector_status))
        } else {
            self.enqueue_tail(gpu, head_rows, stream, observer)
        }
    }

    fn execute_proposal_graph_slot(
        &self,
        target: &Glm53Exl3Model,
        slot: usize,
        binding: Binding,
        body: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        with_failure_owner(
            || {
                let mut io = ProposalGraphIo {
                    gpu: target.gpu(),
                    body: Some(body),
                };
                self.proposal_graphs
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GLM DFlash2 proposal graph mutex poisoned"))?
                    .execute(slot, binding, &mut io)
                    .map_err(anyhow::Error::msg)
            },
            || target.poison_verify(binding.stream),
        )
    }

    fn enqueue_layer_pre_attention(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        layer: &crate::weight_loader::Glm53Dflash2LayerWeights,
        conv_plan: crate::layers::ops::Glm53Dflash2ConvPlan,
        stream: u64,
    ) -> Result<()> {
        let p = self.plan;
        let stream_a = self.region(p.stream_a);
        let stream_b = self.region(p.stream_b);
        let norm = self.region(p.norm);
        let query = self.region(p.query);
        let dynamic = self.region(p.dynamic_conv);

        ops::rms_norm(
            gpu,
            self.rms_norm,
            stream_a.ptr,
            &layer.input_layernorm,
            norm.ptr,
            QUERY_TOKENS,
            HIDDEN,
            1.0e-5,
            stream,
        )?;
        dense(
            norm.ptr,
            layer.attention_conv.kernel_projection.weight,
            dynamic.ptr,
            8,
            1024,
            HIDDEN,
            stream,
        )?;
        self.conv.launch(
            gpu,
            conv_plan,
            Glm53Dflash2ConvPhase::Prepare,
            Glm53Dflash2ConvBuffers {
                input_bf16: norm,
                dynamic_bf16: dynamic,
                base_bf16: exact(
                    layer.attention_conv.base_kernel.weight,
                    conv_plan.base_bytes,
                ),
                output_bf16: stream_b,
            },
            stream,
        )?;
        self.mlp_nvfp4.launch_q_proj(
            gpu,
            layer_index,
            &layer.q_proj,
            stream_b.ptr,
            query.ptr,
            QUERY_TOKENS,
            stream,
        )
    }

    fn enqueue_layer_post_attention_and_mlp(
        &self,
        gpu: &dyn GpuBackend,
        layer_index: usize,
        layer: &crate::weight_loader::Glm53Dflash2LayerWeights,
        conv_plan: crate::layers::ops::Glm53Dflash2ConvPlan,
        stream: u64,
    ) -> Result<()> {
        let p = self.plan;
        let stream_a = self.region(p.stream_a);
        let stream_b = self.region(p.stream_b);
        let norm = self.region(p.norm);
        let attention = self.region(p.attention);
        let dynamic = self.region(p.dynamic_conv);
        let mlp_gate = self.region(p.mlp_gate);
        let mlp_up = self.region(p.mlp_up);
        let mlp_intermediate = self.region(p.mlp_intermediate);

        self.mlp_nvfp4.launch_o_proj(
            gpu,
            layer_index,
            layer.output.weight,
            attention.ptr,
            stream_b.ptr,
            QUERY_TOKENS,
            stream,
        )?;
        self.conv.launch(
            gpu,
            conv_plan,
            Glm53Dflash2ConvPhase::Finish,
            Glm53Dflash2ConvBuffers {
                input_bf16: stream_b,
                dynamic_bf16: dynamic,
                base_bf16: exact(
                    layer.attention_conv.base_kernel.weight,
                    conv_plan.base_bytes,
                ),
                output_bf16: norm,
            },
            stream,
        )?;
        ops::residual_add(
            gpu,
            self.residual_add,
            stream_a.ptr,
            norm.ptr,
            QUERY_TOKENS * HIDDEN,
            stream,
        )?;

        ops::rms_norm(
            gpu,
            self.rms_norm,
            stream_a.ptr,
            &layer.post_attention_layernorm,
            norm.ptr,
            QUERY_TOKENS,
            HIDDEN,
            1.0e-5,
            stream,
        )?;
        dense(
            norm.ptr,
            layer.mlp_conv.kernel_projection.weight,
            dynamic.ptr,
            8,
            1024,
            HIDDEN,
            stream,
        )?;
        self.conv.launch(
            gpu,
            conv_plan,
            Glm53Dflash2ConvPhase::Prepare,
            Glm53Dflash2ConvBuffers {
                input_bf16: norm,
                dynamic_bf16: dynamic,
                base_bf16: exact(layer.mlp_conv.base_kernel.weight, conv_plan.base_bytes),
                output_bf16: stream_b,
            },
            stream,
        )?;
        self.mlp_nvfp4.launch_gate(
            gpu,
            layer_index,
            &layer.gate_proj,
            stream_b.ptr,
            mlp_gate.ptr,
            QUERY_TOKENS,
            stream,
        )?;
        self.mlp_nvfp4.launch_up(
            gpu,
            layer_index,
            &layer.up_proj,
            stream_b.ptr,
            mlp_up.ptr,
            QUERY_TOKENS,
            stream,
        )?;
        ops::silu_mul(
            gpu,
            self.silu_mul,
            mlp_gate.ptr,
            mlp_up.ptr,
            mlp_intermediate.ptr,
            QUERY_TOKENS * INTERMEDIATE,
            stream,
        )?;
        self.mlp_nvfp4.launch_down(
            gpu,
            layer_index,
            &layer.down_proj,
            mlp_intermediate.ptr,
            attention.ptr,
            QUERY_TOKENS,
            stream,
        )?;
        self.conv.launch(
            gpu,
            conv_plan,
            Glm53Dflash2ConvPhase::Finish,
            Glm53Dflash2ConvBuffers {
                input_bf16: attention,
                dynamic_bf16: dynamic,
                base_bf16: exact(layer.mlp_conv.base_kernel.weight, conv_plan.base_bytes),
                output_bf16: stream_b,
            },
            stream,
        )?;
        ops::residual_add(
            gpu,
            self.residual_add,
            stream_a.ptr,
            stream_b.ptr,
            QUERY_TOKENS * HIDDEN,
            stream,
        )
    }

    fn enqueue_tail(
        &self,
        gpu: &dyn GpuBackend,
        head_rows: u32,
        stream: u64,
        mut observer: Option<&mut dyn Glm53Dflash2ProbeObserver>,
    ) -> Result<(GgmlIqBuffer, GgmlIqBuffer)> {
        let p = self.plan;
        let stream_a = self.region(p.stream_a);
        let norm = self.region(p.norm);

        ops::rms_norm(
            gpu,
            self.rms_norm,
            stream_a.ptr,
            &self.weights.norm,
            norm.ptr,
            QUERY_TOKENS,
            HIDDEN,
            1.0e-5,
            stream,
        )?;
        let selected_hidden = exact(
            DevicePtr(norm.ptr.0 + (HIDDEN as u64 * 2)),
            head_rows as usize * HIDDEN as usize * 2,
        );
        let logits = self.prefix(p.logits, head_rows as usize * 154_880 * 2);
        if let Some(observer) = observer.as_mut() {
            observer.observe(ProbeStage::SelectedHidden, selected_hidden, gpu, stream)?;
        }
        if head_rows < PREDICTED_TOKENS {
            let linear = self
                .head_mxfp8
                .as_ref()
                .context("sliced DFlash2 head requires native MXFP8 lm_head")?;
            linear.launch_native_mxfp8(gpu, head_rows, selected_hidden.ptr, logits.ptr, stream)?;
        } else {
            self.head.launch(
                gpu,
                Glm53Exl3Bf16LinearBuffers {
                    input_bf16: exl(selected_hidden),
                    output_bf16: exl(logits),
                    input_f16: exl(exact(self.head_input_f16, selected_hidden.bytes)),
                    output_f16: exl(exact(self.head_output_f16, logits.bytes)),
                    locks_i32: exl(exact(self.head_locks, 4 * 1024 * 1024)),
                    input_hadamard_f16: exl(exact(self.head_hadamard_f16, selected_hidden.bytes)),
                },
                stream,
            )?;
        }
        if let Some(observer) = observer.as_mut() {
            observer.observe(ProbeStage::HeadLogits, logits, gpu, stream)?;
        }
        let topk_plan = Glm53Dflash2TopkPlan::new(1, head_rows, 154_880, 16)?;
        let candidate_ids = self.prefix(p.candidate_ids, topk_plan.candidate_bytes);
        let candidate_scores = self.prefix(p.candidate_scores, topk_plan.unary_bytes);
        let topk_status = self.prefix(p.topk_status, topk_plan.status_bytes);
        self.topk.launch(
            gpu,
            topk_plan,
            Glm53Dflash2TopkBuffers {
                logits_bf16: logits,
                candidates_u32: candidate_ids,
                unary_f32: candidate_scores,
                status_u32: topk_status,
            },
            stream,
        )?;
        let selector_hidden = self.prefix(p.selector_hidden, head_rows as usize * 256 * 2);
        dense(
            selected_hidden.ptr,
            self.weights.selector.hidden_projection.weight,
            selector_hidden.ptr,
            head_rows,
            256,
            HIDDEN,
            stream,
        )?;
        let selector_plan = Glm53Dflash2SelectorPlan::new(
            1,
            head_rows,
            256,
            16,
            154_880,
            154_880,
            self.weights.config.dflash_config.mask_token_id,
        )?;
        let path = self.prefix(p.chosen_ids, selector_plan.path_bytes);
        let selector_status = self.prefix(p.selector_status, selector_plan.status_bytes);
        self.selector.launch(
            gpu,
            selector_plan,
            Glm53Dflash2SelectorBuffers {
                unary_f32: candidate_scores,
                candidates_u32: candidate_ids,
                hidden_bf16: selector_hidden,
                predecessor_bf16: exact(
                    self.weights.selector.predecessor_codebook.weight,
                    selector_plan.codebook_bytes,
                ),
                successor_bf16: exact(
                    self.weights.selector.successor_codebook.weight,
                    selector_plan.codebook_bytes,
                ),
                anchors_u32: exact(self.anchor, selector_plan.anchor_bytes),
                producer_status_u32: topk_status,
                path_u32: path,
                status_u32: selector_status,
            },
            stream,
        )?;
        if let Some(observer) = observer.as_mut() {
            observer.observe(ProbeStage::DraftIds, path, gpu, stream)?;
        }
        Ok((path, selector_status))
    }
}
