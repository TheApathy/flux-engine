// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-copy Safetensors reader and tensor pre-folding helpers for `ckpt_final.safetensors` v3.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use atlas_core::config::LoopAdapterConfig;
use half::bf16;
use memmap2::Mmap;
use serde::Deserialize;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::PassLoraPair;
use crate::weight_map::DenseWeight;

#[derive(Debug, Deserialize)]
pub(super) struct StTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Zero-copy Safetensors reader supporting `BF16` and `F32` tensors.
pub struct SafetensorsReader {
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, StTensorMeta>,
}

impl SafetensorsReader {
    /// Memory-map a `.safetensors` file and parse its header table.
    ///
    /// # Errors
    /// Fails if the file cannot be opened/mapped or has a malformed Safetensors header.
    pub fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("opening loop adapter {}", path.display()))?;
        // SAFETY: Read-only mapping of an immutable checkpoint file on disk.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmapping loop adapter {}", path.display()))?;
        ensure!(
            mmap.len() >= 8,
            "safetensors file too short: {}",
            path.display()
        );
        let header_len = usize::try_from(u64::from_le_bytes(
            mmap[..8].try_into().expect("8-byte slice"),
        ))
        .context("safetensors header length overflow")?;
        let data_start = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= mmap.len())
            .with_context(|| format!("invalid safetensors header bounds in {}", path.display()))?;
        let raw_map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start]).with_context(|| {
                format!("parsing safetensors JSON header in {}", path.display())
            })?;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let info: StTensorMeta = serde_json::from_value(v)
                .with_context(|| format!("invalid tensor entry {k:?} in {}", path.display()))?;
            ensure!(
                info.data_offsets[0] <= info.data_offsets[1]
                    && data_start.saturating_add(info.data_offsets[1]) <= mmap.len(),
                "out-of-bounds tensor {k:?} in {}",
                path.display()
            );
            tensors.insert(k, info);
        }
        Ok(Self {
            mmap,
            data_start,
            tensors,
        })
    }

    fn find_any<'a>(&'a self, candidates: &[String]) -> Option<(&'a str, &'a StTensorMeta)> {
        for key in candidates {
            if let Some((k, meta)) = self.tensors.get_key_value(key.as_str()) {
                return Some((k.as_str(), meta));
            }
        }
        None
    }

    pub(super) fn read_f32_checked(
        &self,
        candidates: &[String],
        expected_elems: Option<usize>,
    ) -> Result<Vec<f32>> {
        let Some((name, meta)) = self.find_any(candidates) else {
            bail!("missing required loop adapter tensor (tried {candidates:?})");
        };
        self.decode_f32(name, meta, expected_elems)
    }

    pub(super) fn read_f32_optional(
        &self,
        candidates: &[String],
        expected_elems: Option<usize>,
    ) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let Some((name, meta)) = self.find_any(candidates) else {
            return Ok(None);
        };
        let vals = self.decode_f32(name, meta, expected_elems)?;
        Ok(Some((meta.shape.clone(), vals)))
    }

    fn decode_f32(
        &self,
        name: &str,
        meta: &StTensorMeta,
        expected_elems: Option<usize>,
    ) -> Result<Vec<f32>> {
        let elems: usize = meta
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .with_context(|| {
                format!(
                    "loop adapter tensor {name} shape {:?} overflows element count",
                    meta.shape
                )
            })?;
        if let Some(exp) = expected_elems {
            ensure!(
                elems == exp,
                "loop adapter tensor {name} has {elems} elements (shape {:?}), expected {exp}",
                meta.shape
            );
        }
        let start = self
            .data_start
            .checked_add(meta.data_offsets[0])
            .with_context(|| format!("offset start overflow for {name}"))?;
        let end = self
            .data_start
            .checked_add(meta.data_offsets[1])
            .with_context(|| format!("offset end overflow for {name}"))?;
        let bytes = self
            .mmap
            .get(start..end)
            .with_context(|| format!("out-of-bounds slice for {name}"))?;
        match meta.dtype.as_str() {
            "F32" => {
                let expected_bytes = elems
                    .checked_mul(4)
                    .with_context(|| format!("F32 byte length overflow for {name}"))?;
                ensure!(
                    bytes.len() == expected_bytes,
                    "F32 byte length mismatch for {name}"
                );
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            "BF16" => {
                let expected_bytes = elems
                    .checked_mul(2)
                    .with_context(|| format!("BF16 byte length overflow for {name}"))?;
                ensure!(
                    bytes.len() == expected_bytes,
                    "BF16 byte length mismatch for {name}"
                );
                Ok(bytes
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect())
            }
            other => bail!("unsupported dtype {other:?} for loop adapter tensor {name}"),
        }
    }
}

pub(super) fn upload_f32(gpu: &dyn GpuBackend, vals: &[f32]) -> Result<DevicePtr> {
    let ptr = gpu.alloc(vals.len() * 4)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.copy_h2d(&bytes, ptr)?;
    Ok(ptr)
}

/// Permute gated `q_proj` `B` matrix from HF head-interleaved `[nq, 2, hd, rank]` to planar `[2, nq, hd, rank]`.
#[must_use]
pub fn permute_gated_q_lora_b(b: &[f32], nq: usize, hd: usize, rank: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; b.len()];
    let half_rows = nq * hd;
    for h_idx in 0..nq {
        for part in 0..2 {
            for d in 0..hd {
                let src_row = (h_idx * 2 + part) * hd + d;
                let dst_row = part * half_rows + h_idx * hd + d;
                out[dst_row * rank..(dst_row + 1) * rank]
                    .copy_from_slice(&b[src_row * rank..(src_row + 1) * rank]);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_lora_pair_host(
    st: &SafetensorsReader,
    cfg: &LoopAdapterConfig,
    prefix: &str,
    target: &str,
    in_dim: usize,
    out_dim: usize,
    pass: Option<usize>,
    permute_gated_q: Option<(usize, usize)>,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let us = target.replace('.', "_");
    let a_keys = vec![
        format!("{prefix}.lora.{target}.a"),
        format!("{prefix}.lora.{target}.lora_A.weight"),
        format!("{prefix}.lora.{us}.a"),
        format!("{prefix}.lora.{us}.lora_A.weight"),
    ];
    let b_keys = vec![
        format!("{prefix}.lora.{target}.b"),
        format!("{prefix}.lora.{target}.lora_B.weight"),
        format!("{prefix}.lora.{us}.b"),
        format!("{prefix}.lora.{us}.lora_B.weight"),
    ];
    let a_elems = cfg
        .lora_rank
        .checked_mul(in_dim)
        .context("LoRA A element count overflow")?;
    let Some((_, a_vals)) = st.read_f32_optional(&a_keys, Some(a_elems))? else {
        return Ok(None);
    };
    let b_elems = out_dim
        .checked_mul(cfg.lora_rank)
        .context("LoRA B element count overflow")?;
    let mut b_vals = st.read_f32_checked(&b_keys, Some(b_elems))?;
    let mut gate = 1.0f32;
    if let Some(p) = pass
        && cfg.per_pass_conditioning
    {
        let (p_idx, rem_idx) = cfg.pass_conditioning_indices(p);
        let pd_keys = vec![
            format!("{prefix}.lora.{target}.pass_delta"),
            format!("{prefix}.lora.{us}.pass_delta"),
        ];
        let rd_keys = vec![
            format!("{prefix}.lora.{target}.rem_delta"),
            format!("{prefix}.lora.{us}.rem_delta"),
        ];
        if let Some((_, pd)) = st.read_f32_optional(&pd_keys, None)? {
            gate += pd.get(p_idx).copied().unwrap_or(0.0);
        }
        if let Some((_, rd)) = st.read_f32_optional(&rd_keys, None)? {
            gate += rd.get(rem_idx).copied().unwrap_or(0.0);
        }
    }
    let scale = (cfg.lora_alpha / (cfg.lora_rank as f32)) * gate;
    for v in &mut b_vals {
        *v *= scale;
    }
    if let Some((nq, hd)) = permute_gated_q {
        b_vals = permute_gated_q_lora_b(&b_vals, nq, hd, cfg.lora_rank);
    }
    Ok(Some((a_vals, b_vals)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_lora_pair(
    st: &SafetensorsReader,
    gpu: &dyn GpuBackend,
    cfg: &LoopAdapterConfig,
    prefix: &str,
    target: &str,
    in_dim: usize,
    out_dim: usize,
    pass: Option<usize>,
    permute_gated_q: Option<(usize, usize)>,
) -> Result<Option<PassLoraPair>> {
    let Some((a_vals, b_vals)) = read_lora_pair_host(
        st,
        cfg,
        prefix,
        target,
        in_dim,
        out_dim,
        pass,
        permute_gated_q,
    )?
    else {
        return Ok(None);
    };
    let a_dev = upload_f32(gpu, &a_vals)?;
    let b_dev = match upload_f32(gpu, &b_vals) {
        Ok(ptr) => ptr,
        Err(err) => {
            let _ = gpu.free(a_dev);
            return Err(err);
        }
    };
    Ok(Some(PassLoraPair {
        a_f32: a_dev,
        b_eff_f32: b_dev,
        in_dim,
        out_dim,
        rank: cfg.lora_rank,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fold_ssm_ba_dense(
    gpu: &dyn GpuBackend,
    base_ba: DenseWeight,
    nv: usize,
    nk: usize,
    h: usize,
    rank: usize,
    b_lora: Option<&(Vec<f32>, Vec<f32>)>,
    a_lora: Option<&(Vec<f32>, Vec<f32>)>,
) -> Result<Option<DenseWeight>> {
    if b_lora.is_none() && a_lora.is_none() {
        return Ok(None);
    }
    let ba_rows = nv * 2;
    let mut raw = vec![0u8; ba_rows * h * 2];
    gpu.copy_d2h(base_ba.weight, &mut raw)?;
    let mut mat: Vec<f32> = raw
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect();
    let vpg = nv / nk;
    for g in 0..nk {
        for v in 0..vpg {
            let vh = g * vpg + v;
            if let Some((la, lb)) = b_lora {
                let dst_row = g * (2 * vpg) + v;
                for col in 0..h {
                    let mut delta = 0.0f32;
                    for r in 0..rank {
                        delta += lb[vh * rank + r] * la[r * h + col];
                    }
                    mat[dst_row * h + col] += delta;
                }
            }
            if let Some((la, lb)) = a_lora {
                let dst_row = g * (2 * vpg) + vpg + v;
                for col in 0..h {
                    let mut delta = 0.0f32;
                    for r in 0..rank {
                        delta += lb[vh * rank + r] * la[r * h + col];
                    }
                    mat[dst_row * h + col] += delta;
                }
            }
        }
    }
    let out_bytes: Vec<u8> = mat
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let ptr = gpu.alloc(out_bytes.len())?;
    gpu.copy_h2d(&out_bytes, ptr)?;
    Ok(Some(DenseWeight { weight: ptr }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_reader_parses_f32_and_bf16_ckpt_final_tensors() {
        let path = std::env::temp_dir().join(format!(
            "flux_loop_st_test_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let f32_vals = [0.25f32, -0.5, 1.75];
        let bf16_vals = [bf16::from_f32(2.0), bf16::from_f32(-3.5)];
        let mut payload = Vec::new();
        for v in f32_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let f32_end = payload.len();
        for v in bf16_vals {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let bf16_end = payload.len();
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "entry.g_state_pass": {
                "dtype": "F32",
                "shape": [3],
                "data_offsets": [0, f32_end],
            },
            "coda.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "BF16",
                "shape": [1, 2],
                "data_offsets": [f32_end, bf16_end],
            }
        })
        .to_string();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&payload);
        std::fs::write(&path, &raw).expect("write safetensors");

        let reader = SafetensorsReader::open(&path).expect("open safetensors");
        let got_f32 = reader
            .read_f32_checked(&["entry.g_state_pass".to_string()], Some(3))
            .expect("read f32");
        assert_eq!(got_f32, f32_vals);
        let got_bf16 = reader
            .read_f32_checked(
                &["coda.0.self_attn.q_proj.lora_A.weight".to_string()],
                Some(2),
            )
            .expect("read bf16 as f32");
        assert_eq!(got_bf16, vec![2.0, -3.5]);
        assert!(
            reader
                .read_f32_checked(&["entry.g_state_pass".to_string()], Some(4))
                .is_err()
        );
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn safetensors_reader_rejects_overflowing_shape_product() {
        let path = std::env::temp_dir().join(format!(
            "flux_loop_st_ovf_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        // Witness W_LOOP_ST_OVF: product wraps 64-bit usize to 0 if unchecked.
        let header = serde_json::json!({
            "evil": {
                "dtype": "F32",
                "shape": [0x075b_6167_ecfe_03e0_u64, 0x0800_0000_0000_0000_u64],
                "data_offsets": [0, 0],
            }
        })
        .to_string();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        std::fs::write(&path, &raw).expect("write safetensors");

        let reader = SafetensorsReader::open(&path).expect("open safetensors");
        assert!(
            reader
                .read_f32_checked(&["evil".to_string()], None)
                .is_err(),
            "overflowing shape product must fail closed"
        );
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }
}
