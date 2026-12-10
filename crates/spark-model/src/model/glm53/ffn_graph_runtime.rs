// SPDX-License-Identifier: AGPL-3.0-only

//! I/O adapter for exact, position-free verifier FFN graph groups.
use super::dispatch::Glm53Dispatcher;
use super::ffn_graph::{
    Binding, FixedGraphCache, GraphCache, GraphIo, Key, Setting, VERIFY_AUX_ENTRIES,
    VerifyAuxStage, verify_aux_slot,
};
use crate::layers::ops::{
    glm53_exact_verify_active, glm53_exact_wide_prefill_active, glm53_layer_major_prefill_active,
};
use crate::layers::{Glm53TargetEvent, Glm53TargetFfnKind};
use anyhow::{Result, ensure};
use spark_runtime::gpu::{GpuBackend, GraphHandle};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::sync::Mutex;

fn environment() -> BTreeMap<OsString, OsString> {
    std::env::vars_os()
        .filter(|(k, _)| k.as_encoded_bytes().starts_with(b"ATLAS_GLM53_"))
        .collect()
}

pub(super) struct FfnGraphs {
    setting: Setting,
    scalar: bool,
    environment: BTreeMap<OsString, OsString>,
    cache: Mutex<GraphCache>,
    verify_aux: Mutex<FixedGraphCache<VERIFY_AUX_ENTRIES>>,
}

/// `ATLAS_GLM53_FFN_GRAPHS_SCALAR`: extend the position-free MoE graph groups
/// to the one-row decode walk. Strict: absent or `0` off, exactly `1` on, and
/// it requires `ATLAS_GLM53_FFN_GRAPHS=1`.
pub(super) fn parse_scalar_setting(value: Option<&std::ffi::OsStr>, base: bool) -> Result<bool> {
    let on = match value {
        None => false,
        Some(v) if v == "0" => false,
        Some(v) if v == "1" => true,
        _ => anyhow::bail!("ATLAS_GLM53_FFN_GRAPHS_SCALAR must be absent or exactly 0 or 1"),
    };
    ensure!(
        !on || base,
        "ATLAS_GLM53_FFN_GRAPHS_SCALAR=1 requires ATLAS_GLM53_FFN_GRAPHS=1"
    );
    Ok(on)
}

impl FfnGraphs {
    pub(super) fn disabled() -> Self {
        Self {
            setting: Setting::parse(Some(std::ffi::OsStr::new("0")))
                .expect("constant 0 is valid FfnGraphs setting"),
            scalar: false,
            environment: BTreeMap::new(),
            cache: Mutex::new(GraphCache::new()),
            verify_aux: Mutex::new(FixedGraphCache::new()),
        }
    }

    pub(super) fn from_env() -> Result<Self> {
        let setting = Setting::parse(std::env::var_os("ATLAS_GLM53_FFN_GRAPHS").as_deref())
            .map_err(anyhow::Error::msg)?;
        let scalar = parse_scalar_setting(
            std::env::var_os("ATLAS_GLM53_FFN_GRAPHS_SCALAR").as_deref(),
            setting.enabled(),
        )?;
        let environment = if setting.enabled() {
            environment()
        } else {
            BTreeMap::new()
        };
        if setting.enabled() {
            for key in [
                "ATLAS_GLM53_EXACT_VERIFY",
                "ATLAS_GLM53_EXACT_WIDE_ROWEXACT",
                "ATLAS_GLM53_EXL3_ROUTE_PRIVATE",
            ] {
                ensure!(
                    environment
                        .get(std::ffi::OsStr::new(key))
                        .is_some_and(|v| v == "1"),
                    "FFN graphs require {key}=1"
                );
            }
            ensure!(
                environment
                    .get(std::ffi::OsStr::new("ATLAS_GLM53_EXL3_MOE"))
                    .is_none_or(|v| v == "fused"),
                "FFN graphs require fused MoE"
            );
            for key in ["ATLAS_GLM53_WIDE_TIMING", "ATLAS_GLM53_DUMP_DIR"] {
                ensure!(
                    !environment.contains_key(std::ffi::OsStr::new(key)),
                    "FFN graphs exclude {key}"
                );
            }
            tracing::info!(
                "GLM FFN graphs armed: exact position-free prologue/dense/MoE+PreAttn/tail groups, lazy warm/capture/replay, max_entries=364 scalar_walk={scalar}"
            );
        }
        Ok(Self {
            setting,
            scalar,
            environment,
            cache: Mutex::new(GraphCache::new()),
            verify_aux: Mutex::new(FixedGraphCache::new()),
        })
    }

    /// Whether the one-row decode walk may run its MoE groups as graphs.
    pub(super) fn eligible_scalar(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<bool> {
        if !self.setting.enabled() || !self.scalar {
            return Ok(false);
        }
        ensure!(
            self.environment == environment(),
            "GLM FFN graph configuration changed after construction"
        );
        if glm53_layer_major_prefill_active() || glm53_exact_wide_prefill_active() {
            return Ok(false);
        }
        // The target-only decode walk runs on the legacy default stream, which
        // cannot host a graph. That is a reason to decline the graph and launch
        // eagerly, not a reason to fail the step: the scalar walk is a valid
        // configuration that simply gets no graph. (The wide-verify `eligible`
        // below keeps its hard check, because its caller has already committed
        // to a private stream and a null one there would be a real defect.)
        if stream == 0 || gpu.stream_is_capturing(stream) {
            return Ok(false);
        }
        Ok(true)
    }

    pub(super) fn execute_scalar(
        &self,
        dispatcher: &Glm53Dispatcher<'_>,
        gpu: &dyn GpuBackend,
        layer: u32,
        binding: Binding,
    ) -> Result<()> {
        let key = Key::new_scalar(layer).map_err(anyhow::Error::msg)?;
        let mut io = Adapter {
            gpu,
            body: Some(GraphBody::ScalarMoe { dispatcher, layer }),
            stream: binding.stream,
        };
        self.cache
            .lock()
            .map_err(|_| anyhow::anyhow!("FFN graph owner mutex poisoned"))?
            .execute(key, binding, &mut io)
            .map_err(anyhow::Error::msg)
    }

    pub(super) fn eligible(
        &self,
        gpu: &dyn GpuBackend,
        rows: u32,
        stream: u64,
        has_capture: bool,
    ) -> Result<bool> {
        if !self.setting.enabled() {
            return Ok(false);
        }
        ensure!(
            self.environment == environment(),
            "GLM FFN graph configuration changed after construction"
        );
        if has_capture || glm53_layer_major_prefill_active() || glm53_exact_wide_prefill_active() {
            return Ok(false);
        }
        ensure!(
            (2..=8).contains(&rows) && glm53_exact_verify_active(),
            "FFN graphs require exact verification scope"
        );
        ensure!(
            stream != 0 && !gpu.stream_is_capturing(stream),
            "FFN graphs require eager nonzero stream"
        );
        Ok(true)
    }

    /// Execute fused verification prologue (`ExpandMhc + PreAttention(0)`).
    pub(super) fn execute_prologue(
        &self,
        dispatcher: &Glm53Dispatcher<'_>,
        gpu: &dyn GpuBackend,
        rows: u32,
        binding: Binding,
    ) -> Result<()> {
        let slot = verify_aux_slot(rows, VerifyAuxStage::Prologue).map_err(anyhow::Error::msg)?;
        let mut io = Adapter {
            gpu,
            body: Some(GraphBody::VerifyPrologue { dispatcher }),
            stream: binding.stream,
        };
        self.verify_aux
            .lock()
            .map_err(|_| anyhow::anyhow!("FFN aux graph owner mutex poisoned"))?
            .execute(slot, binding, &mut io)
            .map_err(anyhow::Error::msg)
    }

    /// Execute fused verification dense block
    /// (`PostAttention(L) + Ffn(Dense, L) + PostFfn(L) + PreAttention(L+1)`).
    pub(super) fn execute_dense(
        &self,
        dispatcher: &Glm53Dispatcher<'_>,
        gpu: &dyn GpuBackend,
        rows: u32,
        layer: u32,
        binding: Binding,
    ) -> Result<()> {
        let slot =
            verify_aux_slot(rows, VerifyAuxStage::Dense(layer)).map_err(anyhow::Error::msg)?;
        let mut io = Adapter {
            gpu,
            body: Some(GraphBody::VerifyDense { dispatcher, layer }),
            stream: binding.stream,
        };
        self.verify_aux
            .lock()
            .map_err(|_| anyhow::anyhow!("FFN aux graph owner mutex poisoned"))?
            .execute(slot, binding, &mut io)
            .map_err(anyhow::Error::msg)
    }

    /// Execute fused verification MoE block:
    /// - `layer in 3..=43`: `PostAttention(L) + Ffn(Moe, L) + PostFfn(L) + [CaptureWidenedMhc] + PreAttention(L+1)`
    /// - `layer == 44`: `PostAttention(44) + Ffn(Moe, 44) + PostFfn(44) + OrderedMean + FinalNormF32 + LmHeadF32`
    pub(super) fn execute(
        &self,
        dispatcher: &Glm53Dispatcher<'_>,
        gpu: &dyn GpuBackend,
        rows: u32,
        layer: u32,
        capture_slot: Option<u32>,
        binding: Binding,
    ) -> Result<()> {
        let key = Key::new(rows, layer).map_err(anyhow::Error::msg)?;
        let body = if layer == 44 {
            ensure!(
                capture_slot.is_none(),
                "GLM final layer 44 cannot carry a capture tap"
            );
            GraphBody::VerifyFinalMoe { dispatcher, layer }
        } else {
            GraphBody::VerifyMoe {
                dispatcher,
                layer,
                capture_slot,
            }
        };
        let mut io = Adapter {
            gpu,
            body: Some(body),
            stream: binding.stream,
        };
        self.cache
            .lock()
            .map_err(|_| anyhow::anyhow!("FFN graph owner mutex poisoned"))?
            .execute(key, binding, &mut io)
            .map_err(anyhow::Error::msg)
    }

    pub(super) fn drain(&self, gpu: &dyn GpuBackend) -> Result<()> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut aux = self.verify_aux.lock().unwrap_or_else(|e| e.into_inner());
        if self.setting.enabled() {
            let row_counts = cache.row_counts();
            tracing::info!(
                counts = ?cache.counts(),
                aux_counts = ?aux.counts(),
                rows_2_through_8 = ?&row_counts[..super::ffn_graph::SCALAR_ROW_SLOT],
                scalar_row_1 = ?row_counts[super::ffn_graph::SCALAR_ROW_SLOT],
                "GLM FFN graphs closed"
            );
        }
        let mut io = Adapter {
            gpu,
            body: None,
            stream: 0,
        };
        cache.drain(&mut io).map_err(anyhow::Error::msg)?;
        aux.drain(&mut io).map_err(anyhow::Error::msg)
    }
}

enum GraphBody<'a, 'w> {
    ScalarMoe {
        dispatcher: &'a Glm53Dispatcher<'w>,
        layer: u32,
    },
    VerifyPrologue {
        dispatcher: &'a Glm53Dispatcher<'w>,
    },
    VerifyDense {
        dispatcher: &'a Glm53Dispatcher<'w>,
        layer: u32,
    },
    VerifyMoe {
        dispatcher: &'a Glm53Dispatcher<'w>,
        layer: u32,
        capture_slot: Option<u32>,
    },
    VerifyFinalMoe {
        dispatcher: &'a Glm53Dispatcher<'w>,
        layer: u32,
    },
}

struct Adapter<'a, 'w> {
    gpu: &'a dyn GpuBackend,
    body: Option<GraphBody<'a, 'w>>,
    stream: u64,
}
impl GraphIo for Adapter<'_, '_> {
    fn dispatch(&mut self) -> std::result::Result<(), String> {
        let body = self
            .body
            .as_ref()
            .ok_or("FFN graph cleanup cannot dispatch")?;
        let dispatch_one = |dispatcher: &Glm53Dispatcher<'_>, event: &Glm53TargetEvent| {
            dispatcher
                .dispatch(self.gpu, event, self.stream)
                .map_err(|e| format!("{e:#}"))
        };
        match *body {
            GraphBody::ScalarMoe { dispatcher, layer } => {
                for event in [
                    Glm53TargetEvent::PostAttention { layer },
                    Glm53TargetEvent::Ffn {
                        layer,
                        kind: Glm53TargetFfnKind::Moe,
                    },
                    Glm53TargetEvent::PostFfn { layer },
                ] {
                    dispatch_one(dispatcher, &event)?;
                }
            }
            GraphBody::VerifyPrologue { dispatcher } => {
                for event in [
                    Glm53TargetEvent::ExpandMhc,
                    Glm53TargetEvent::PreAttention { layer: 0 },
                ] {
                    dispatch_one(dispatcher, &event)?;
                }
            }
            GraphBody::VerifyDense { dispatcher, layer } => {
                for event in [
                    Glm53TargetEvent::PostAttention { layer },
                    Glm53TargetEvent::Ffn {
                        layer,
                        kind: Glm53TargetFfnKind::Dense,
                    },
                    Glm53TargetEvent::PostFfn { layer },
                    Glm53TargetEvent::PreAttention { layer: layer + 1 },
                ] {
                    dispatch_one(dispatcher, &event)?;
                }
            }
            GraphBody::VerifyMoe {
                dispatcher,
                layer,
                capture_slot,
            } => {
                for event in [
                    Glm53TargetEvent::PostAttention { layer },
                    Glm53TargetEvent::Ffn {
                        layer,
                        kind: Glm53TargetFfnKind::Moe,
                    },
                    Glm53TargetEvent::PostFfn { layer },
                ] {
                    dispatch_one(dispatcher, &event)?;
                }
                if let Some(slot) = capture_slot {
                    dispatch_one(
                        dispatcher,
                        &Glm53TargetEvent::CaptureWidenedMhc { layer, slot },
                    )?;
                }
                dispatch_one(
                    dispatcher,
                    &Glm53TargetEvent::PreAttention { layer: layer + 1 },
                )?;
            }
            GraphBody::VerifyFinalMoe { dispatcher, layer } => {
                for event in [
                    Glm53TargetEvent::PostAttention { layer },
                    Glm53TargetEvent::Ffn {
                        layer,
                        kind: Glm53TargetFfnKind::Moe,
                    },
                    Glm53TargetEvent::PostFfn { layer },
                    Glm53TargetEvent::OrderedMean,
                    Glm53TargetEvent::FinalNormF32,
                    Glm53TargetEvent::LmHeadF32,
                ] {
                    dispatch_one(dispatcher, &event)?;
                }
            }
        }
        Ok(())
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

#[cfg(test)]
mod scalar_setting_tests {
    use super::parse_scalar_setting;
    use crate::layers::{
        Glm53TargetEvent, Glm53TargetFfnKind, Glm53TargetGeometry, Glm53TargetSchedule,
    };
    use std::ffi::OsStr;

    #[test]
    fn scalar_graphs_are_strict_default_off_and_require_the_base_flag() {
        assert!(!parse_scalar_setting(None, false).unwrap());
        assert!(!parse_scalar_setting(None, true).unwrap());
        assert!(!parse_scalar_setting(Some(OsStr::new("0")), true).unwrap());
        assert!(parse_scalar_setting(Some(OsStr::new("1")), true).unwrap());
        assert!(parse_scalar_setting(Some(OsStr::new("1")), false).is_err());
        for bad in ["", "true", "2", " 1"] {
            assert!(parse_scalar_setting(Some(OsStr::new(bad)), true).is_err());
        }
    }

    #[test]
    fn fused_verify_graph_groups_partition_all_234_schedule_events_exactly() {
        let schedule = Glm53TargetSchedule::new(Glm53TargetGeometry::exact(8)).unwrap();
        let mut events = schedule.events().iter().peekable();
        let mut replayed = Vec::with_capacity(schedule.events().len());
        let mut graph_launches = 0usize;
        let mut eager_attention = 0usize;

        while let Some(event) = events.next() {
            match event {
                Glm53TargetEvent::ExpandMhc => {
                    assert_eq!(
                        events.next(),
                        Some(&Glm53TargetEvent::PreAttention { layer: 0 })
                    );
                    replayed.push(Glm53TargetEvent::ExpandMhc);
                    replayed.push(Glm53TargetEvent::PreAttention { layer: 0 });
                    graph_launches += 1;
                }
                Glm53TargetEvent::PostAttention { layer } if (0..=2).contains(layer) => {
                    let ffn = Glm53TargetEvent::Ffn {
                        layer: *layer,
                        kind: Glm53TargetFfnKind::Dense,
                    };
                    let post = Glm53TargetEvent::PostFfn { layer: *layer };
                    let next_pre = Glm53TargetEvent::PreAttention { layer: *layer + 1 };
                    assert_eq!(events.next(), Some(&ffn));
                    assert_eq!(events.next(), Some(&post));
                    assert_eq!(events.next(), Some(&next_pre));
                    replayed.extend([*event, ffn, post, next_pre]);
                    graph_launches += 1;
                }
                Glm53TargetEvent::PostAttention { layer } if (3..=43).contains(layer) => {
                    let ffn = Glm53TargetEvent::Ffn {
                        layer: *layer,
                        kind: Glm53TargetFfnKind::Moe,
                    };
                    let post = Glm53TargetEvent::PostFfn { layer: *layer };
                    assert_eq!(events.next(), Some(&ffn));
                    assert_eq!(events.next(), Some(&post));
                    replayed.extend([*event, ffn, post]);
                    if let Some(&&Glm53TargetEvent::CaptureWidenedMhc {
                        layer: cap_layer,
                        slot,
                    }) = events.peek()
                    {
                        assert_eq!(cap_layer, *layer);
                        let _ = events.next();
                        replayed.push(Glm53TargetEvent::CaptureWidenedMhc {
                            layer: *layer,
                            slot,
                        });
                    }
                    let next_pre = Glm53TargetEvent::PreAttention { layer: *layer + 1 };
                    assert_eq!(events.next(), Some(&next_pre));
                    replayed.push(next_pre);
                    graph_launches += 1;
                }
                Glm53TargetEvent::PostAttention { layer: 44 } => {
                    let ffn = Glm53TargetEvent::Ffn {
                        layer: 44,
                        kind: Glm53TargetFfnKind::Moe,
                    };
                    let post = Glm53TargetEvent::PostFfn { layer: 44 };
                    assert_eq!(events.next(), Some(&ffn));
                    assert_eq!(events.next(), Some(&post));
                    assert_eq!(events.next(), Some(&Glm53TargetEvent::OrderedMean));
                    assert_eq!(events.next(), Some(&Glm53TargetEvent::FinalNormF32));
                    assert_eq!(events.next(), Some(&Glm53TargetEvent::LmHeadF32));
                    replayed.extend([
                        *event,
                        ffn,
                        post,
                        Glm53TargetEvent::OrderedMean,
                        Glm53TargetEvent::FinalNormF32,
                        Glm53TargetEvent::LmHeadF32,
                    ]);
                    graph_launches += 1;
                }
                Glm53TargetEvent::Attention { .. } => {
                    replayed.push(*event);
                    eager_attention += 1;
                }
                other => panic!("unexpected ungraphed non-attention event: {other:?}"),
            }
        }

        assert_eq!(replayed.as_slice(), schedule.events());
        assert_eq!(graph_launches, 46); // 1 prologue + 3 dense + 42 MoE (incl. final tail)
        assert_eq!(eager_attention, 45);
    }
}
