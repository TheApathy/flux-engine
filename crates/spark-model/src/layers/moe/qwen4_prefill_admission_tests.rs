// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[test]
fn complete_fp8_does_not_require_unused_nvfp4_kernel() {
    assert!(projection_bundle_valid([Some(1); 4], 1, false, 0));
    assert!(!projection_bundle_valid([Some(1); 4], 0, true, 1));
}

#[test]
fn absent_predequant_requires_nvfp4_weight_and_kernel() {
    assert!(projection_bundle_valid([None; 4], 0, true, 1));
    assert!(!projection_bundle_valid([None; 4], 1, false, 1));
    assert!(!projection_bundle_valid([None; 4], 1, true, 0));
}

#[test]
fn every_partial_or_null_predequant_bundle_rejects() {
    for mask in 1..15 {
        let values = std::array::from_fn(|i| (mask & (1 << i) != 0).then_some(1));
        assert!(!projection_bundle_valid(values, 1, true, 1));
    }
    for null_index in 0..4 {
        let mut values = [Some(1); 4];
        values[null_index] = Some(0);
        assert!(!projection_bundle_valid(values, 1, true, 1));
    }
}

#[test]
fn null_or_nonfinite_expert_metadata_rejects() {
    let valid = QuantizedWeight {
        weight: DevicePtr(1),
        weight_scale: DevicePtr(2),
        weight_scale_2: 1.0,
        input_scale: DevicePtr::NULL, // unused by selected W4A16 kernels
    };
    assert!(weight_valid(&valid));
    assert!(!weight_valid(&QuantizedWeight::null()));
    assert!(!weight_valid(&QuantizedWeight {
        weight_scale: DevicePtr::NULL,
        ..valid
    }));
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!weight_valid(&QuantizedWeight {
            weight_scale_2: bad,
            ..valid
        }));
    }
    let mut expert = ExpertWeight {
        gate_proj: valid,
        up_proj: valid,
        down_proj: valid,
    };
    assert!(expert_valid(&expert));
    expert.up_proj = QuantizedWeight::null();
    assert!(!expert_valid(&expert));
}

#[test]
fn every_original_pointer_table_component_is_required() {
    for missing in 0..3 {
        let mut pointers = [DevicePtr(1); 3];
        pointers[missing] = DevicePtr::NULL;
        assert!(!table_valid(&ExpertPtrTable {
            packed_ptrs: pointers[0],
            scale_ptrs: pointers[1],
            scale2_vals: pointers[2],
        }));
    }
    assert!(table_valid(&ExpertPtrTable {
        packed_ptrs: DevicePtr(1),
        scale_ptrs: DevicePtr(2),
        scale2_vals: DevicePtr(3),
    }));
}
