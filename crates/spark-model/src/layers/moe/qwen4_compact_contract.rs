// SPDX-License-Identifier: AGPL-3.0-only

//! Private compact planner ABI. Byte encoding never reads Rust padding.

pub(super) const WORKSPACE_BYTES: usize = 86_064;
pub(super) const CONTRACT_BYTES: usize = 64;
pub(super) const ARENA_BYTES: usize = WORKSPACE_BYTES + CONTRACT_BYTES;
pub(super) const GRID: u32 = 4096;
pub(super) const MAX_ITEMS: u32 = 10_752;
/// Kernel `M_LARGE`: the planner's work-item capacity (MAX_ITEMS) is sized
/// for 65536 rows x top-10 / 64-row tiles + one partial tile per expert (expert-major
/// super-chunks; was 16384).
pub(super) const MAX_ROWS: usize = 65_536;

/// Canonical MoE trunk geometries admitted by SM121a compact MoE (`Flash-Next` and `Qwen4-35B-A3B`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4MoeShape {
    pub hidden: usize,
    pub residual_width: usize,
    pub inter: usize,
    pub shared_inter: usize,
    pub experts: usize,
    pub top_k: usize,
    pub num_layers: usize,
    pub num_attn_layers: usize,
    pub num_ssm_layers: usize,
}

#[allow(dead_code)]
impl Qwen4MoeShape {
    pub(crate) const FLASH_NEXT: Self = Self {
        hidden: 2_560,
        residual_width: 10_240,
        inter: 640,
        shared_inter: 640,
        experts: 512,
        top_k: 10,
        num_layers: 48,
        num_attn_layers: 12,
        num_ssm_layers: 36,
    };

    pub(crate) const QWEN4_35B: Self = Self {
        hidden: 2_048,
        residual_width: 8_192,
        inter: 512,
        shared_inter: 512,
        experts: 256,
        top_k: 8,
        num_layers: 40,
        num_attn_layers: 10,
        num_ssm_layers: 30,
    };

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn from_trunk_dims(
        hidden: usize,
        residual_width: usize,
        inter: usize,
        shared_inter: usize,
        experts: usize,
        top_k: usize,
        num_layers: usize,
        num_attn_layers: usize,
        num_ssm_layers: usize,
    ) -> Option<Self> {
        match (
            hidden,
            residual_width,
            inter,
            shared_inter,
            experts,
            top_k,
            num_layers,
            num_attn_layers,
            num_ssm_layers,
        ) {
            (2_560, 10_240, 640, 640, 512, 10, 48, 12, 36) => Some(Self::FLASH_NEXT),
            (2_048, 8_192, 512, 512, 256, 8, 40, 10, 30) => Some(Self::QWEN4_35B),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn from_moe_dims(
        hidden: usize,
        inter: usize,
        experts: usize,
        top_k: usize,
    ) -> Option<Self> {
        match (hidden, inter, experts, top_k) {
            (2_560, 640, 512, 10) => Some(Self::FLASH_NEXT),
            (2_048, 512, 256, 8) => Some(Self::QWEN4_35B),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn cache_idx(self) -> usize {
        if self.hidden == 2_048 { 1 } else { 0 }
    }

    #[must_use]
    pub(crate) const fn routed_const_tag(self) -> &'static str {
        if self.hidden == 2_048 {
            "routed_e256_h2048_i512_k8"
        } else {
            "routed"
        }
    }

    #[must_use]
    pub(crate) const fn shared_const_tag(self) -> &'static str {
        if self.hidden == 2_048 {
            "shared_h2048_i512"
        } else {
            "shared"
        }
    }

    #[must_use]
    pub(crate) const fn hidden_u32(self) -> u32 {
        self.hidden as u32
    }

    #[must_use]
    pub(crate) const fn inter_u32(self) -> u32 {
        self.inter as u32
    }

    #[must_use]
    pub(crate) const fn shared_inter_u32(self) -> u32 {
        self.shared_inter as u32
    }

    #[must_use]
    pub(crate) const fn experts_u32(self) -> u32 {
        self.experts as u32
    }

    #[must_use]
    pub(crate) const fn top_k_u32(self) -> u32 {
        self.top_k as u32
    }

    #[must_use]
    pub(crate) const fn gu_n_tiles_64(self) -> usize {
        self.inter / 64
    }

    #[must_use]
    pub(crate) const fn gu_n_tiles_128(self) -> usize {
        self.inter / 128
    }

    #[must_use]
    pub(crate) const fn dn_n_tiles_128(self) -> usize {
        self.hidden / 128
    }

    #[must_use]
    pub(crate) const fn dn_n_tiles_256(self) -> usize {
        self.hidden / 256
    }

    #[must_use]
    pub(crate) const fn xq_mxfp8_bytes_per_row(self) -> usize {
        self.hidden + self.hidden / 32
    }

    #[must_use]
    pub(crate) const fn oq_mxfp8_bytes_per_row(self) -> usize {
        self.inter + self.inter / 32
    }

    #[must_use]
    pub(crate) const fn shared_oq_mxfp8_bytes_per_row(self) -> usize {
        self.shared_inter + self.shared_inter / 32
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_gu_slices(self) -> usize {
        (self.shared_inter / 128) * (self.hidden / 64)
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_dn_slices(self) -> usize {
        (self.hidden / 256) * (self.shared_inter / 64)
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_total_slices(self) -> u32 {
        (self.shared_pretranscode_gu_slices() + self.shared_pretranscode_dn_slices()) as u32
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_gu_q_bytes(self) -> usize {
        self.shared_pretranscode_gu_slices() * 16_384
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_gu_s_bytes(self) -> usize {
        self.shared_pretranscode_gu_slices() * 512
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_dn_q_bytes(self) -> usize {
        self.shared_pretranscode_dn_slices() * 16_384
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_dn_s_bytes(self) -> usize {
        self.shared_pretranscode_dn_slices() * 512
    }

    #[must_use]
    pub(crate) const fn shared_pretranscode_total_bytes(self) -> usize {
        self.shared_pretranscode_gu_q_bytes()
            + self.shared_pretranscode_gu_s_bytes()
            + self.shared_pretranscode_dn_q_bytes()
            + self.shared_pretranscode_dn_s_bytes()
    }

    #[must_use]
    pub(crate) const fn v28_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (90_880, 90_304)
        } else {
            (91_072, 90_352)
        }
    }

    #[must_use]
    pub(crate) const fn v28_m16_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (20_992, 19_680)
        } else {
            (21_184, 19_712)
        }
    }

    #[must_use]
    pub(crate) const fn v28_m32_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (41_344, 39_776)
        } else {
            (41_536, 39_808)
        }
    }

    #[must_use]
    pub(crate) const fn v29_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (86_720, 85_664)
        } else {
            (86_912, 85_696)
        }
    }

    #[must_use]
    pub(crate) const fn v30_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (47_552, 46_112)
        } else {
            (47_744, 46_144)
        }
    }

    #[must_use]
    pub(crate) const fn v31_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (91_712, 90_624)
        } else {
            (91_904, 90_672)
        }
    }

    #[must_use]
    pub(crate) const fn w4a4_flat_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (39_488, 43_584)
        } else {
            (39_488, 44_608)
        }
    }

    #[must_use]
    pub(crate) const fn w4a4_ts4e_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (41_408, 44_320)
        } else {
            (41_600, 45_376)
        }
    }

    #[must_use]
    pub(crate) const fn w4a4_accum_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (44_096, 44_832)
        } else {
            (45_120, 45_888)
        }
    }

    #[must_use]
    pub(crate) const fn w4a4_accum_fka_smem(self) -> (u32, u32) {
        if self.hidden == 2_048 {
            (62_528, 63_264)
        } else {
            (72_768, 73_536)
        }
    }
}

pub(super) fn parse(value: Option<&str>) -> Result<bool, &'static str> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err("must be exactly 0 or 1"),
    }
}

#[allow(dead_code)]
pub(crate) fn contract_for_shape(
    rows: usize,
    shape: Qwen4MoeShape,
) -> Result<[u8; CONTRACT_BYTES], &'static str> {
    if !(2..=MAX_ROWS).contains(&rows) {
        return Err("compact prefill requires 2..=65536 rows");
    }
    let words = [
        1,
        rows as u32,
        shape.hidden_u32(),
        shape.inter_u32(),
        shape.experts_u32(),
        shape.top_k_u32(),
        rows as u32 * shape.top_k_u32(),
        64,
        64,
        GRID,
        MAX_ITEMS,
        WORKSPACE_BYTES as u32,
        0,
        0,
    ];
    let mut bytes = [0; CONTRACT_BYTES];
    bytes[..8].copy_from_slice(&0x4f52494749363430u64.to_le_bytes());
    for (slot, word) in bytes[8..].chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    Ok(bytes)
}

pub(super) fn contract(rows: usize) -> Result<[u8; CONTRACT_BYTES], &'static str> {
    contract_for_shape(rows, Qwen4MoeShape::FLASH_NEXT)
}

pub(super) fn check_status(status: i32) -> Result<(), &'static str> {
    if status == 1 {
        Ok(())
    } else {
        Err("compact planner/GEMM did not complete successfully")
    }
}

pub(super) fn bundle_matches(selected: bool, handles: Option<(u64, u64)>) -> bool {
    match (selected, handles) {
        (false, None) => true,
        (true, Some((plan, gemm))) => plan != 0 && gemm != 0,
        _ => false,
    }
}

pub(super) fn region(ptr: u64, bytes: usize, alignment: u64) -> Result<(u64, u64), &'static str> {
    if ptr == 0 || bytes == 0 || alignment == 0 || !ptr.is_multiple_of(alignment) {
        return Err("compact buffer is null, empty, or misaligned");
    }
    ptr.checked_add(bytes as u64)
        .map(|end| (ptr, end))
        .ok_or("compact buffer extent overflows")
}

pub(super) fn disjoint(a: (u64, u64), b: (u64, u64)) -> bool {
    a.1 <= b.0 || b.1 <= a.0
}

#[cfg(test)]
mod shape_tests {
    use super::*;

    #[test]
    fn qwen4_35b_and_flash_next_shapes_encode_exact_geometry_and_contract() {
        let s35 = Qwen4MoeShape::QWEN4_35B;
        let sfn = Qwen4MoeShape::FLASH_NEXT;
        assert_eq!(
            Qwen4MoeShape::from_moe_dims(2_048, 512, 256, 8),
            Some(Qwen4MoeShape::QWEN4_35B)
        );
        assert_eq!(
            Qwen4MoeShape::from_moe_dims(2_560, 640, 512, 10),
            Some(Qwen4MoeShape::FLASH_NEXT)
        );
        assert_eq!(Qwen4MoeShape::from_moe_dims(2_048, 640, 256, 8), None);
        assert_eq!(s35.routed_const_tag(), "routed_e256_h2048_i512_k8");
        assert_eq!(sfn.routed_const_tag(), "routed");
        assert_eq!(s35.shared_const_tag(), "shared_h2048_i512");
        assert_eq!(sfn.shared_const_tag(), "shared");
        assert_eq!(s35.gu_n_tiles_128(), 4);
        assert_eq!(s35.dn_n_tiles_128(), 16);
        assert_eq!(s35.dn_n_tiles_256(), 8);
        assert_eq!(s35.xq_mxfp8_bytes_per_row(), 2_112);
        assert_eq!(s35.oq_mxfp8_bytes_per_row(), 528);
        assert_eq!(s35.shared_pretranscode_gu_slices(), 128);
        assert_eq!(s35.shared_pretranscode_dn_slices(), 64);
        assert_eq!(s35.shared_pretranscode_total_bytes(), 3_244_032);
        assert_eq!(sfn.shared_pretranscode_total_bytes(), 5_068_800);
        assert_eq!(s35.v28_ts4e_smem(), (90_880, 90_304));
        assert_eq!(s35.w4a4_flat_smem(), (39_488, 43_584));
        assert_eq!(s35.w4a4_ts4e_smem(), (41_408, 44_320));
        assert_eq!(s35.w4a4_accum_fka_smem(), (62_528, 63_264));

        let c35 = contract_for_shape(16_384, s35).unwrap();
        let word = |idx: usize| {
            let off = 8 + idx * 4;
            u32::from_le_bytes([c35[off], c35[off + 1], c35[off + 2], c35[off + 3]])
        };
        assert_eq!(word(1), 16_384);
        assert_eq!(word(2), 2_048);
        assert_eq!(word(3), 512);
        assert_eq!(word(4), 256);
        assert_eq!(word(5), 8);
        assert_eq!(word(6), 16_384 * 8);
    }
}
