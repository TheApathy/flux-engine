// SPDX-License-Identifier: AGPL-3.0-only

//! Integration tests for Wave-4 Track 2:
//! - Gosset `E_8 ∩ E2M1^8` (`E8-NVFP4`, `2.50 bpw`) direct-to-`E2M1` quantizer & GEMM reference
//! - `OMMA.SF.SP.168128` 2:4 Sparse `NVFP4` (`2.75 bpw`) + `FP8 E4M3` Hessian `EoRA`

use atlas_quant::e8_nvfp4::{
    E8Nvfp4Codebook, E8Nvfp4Error, E8Nvfp4QuantizedMatrix, E8QuantConfig, PrecomputedHessian,
    evaluate_quant_metrics, quantize_e8_nvfp4, quantize_e8_nvfp4_with_factors,
    verify_e8_e2m1_shells,
};
use atlas_quant::sparse_nvfp4_eora::{
    Fp8EoraAdapter, SparseNvfp4Config, SparseNvfp4Error, SparseNvfp4Matrix,
    quantize_sparse_nvfp4_with_eora, quantize_sparse_nvfp4_with_factors,
};

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<E8Nvfp4Codebook>();
    assert_send_sync::<E8Nvfp4QuantizedMatrix>();
    assert_send_sync::<PrecomputedHessian>();
    assert_send_sync::<E8Nvfp4Error>();
    assert_send_sync::<SparseNvfp4Matrix>();
    assert_send_sync::<Fp8EoraAdapter>();
    assert_send_sync::<SparseNvfp4Error>();
};

#[test]
fn integration_e8_nvfp4_gemm_and_precomputed_factors_parity() {
    let shells = verify_e8_e2m1_shells();
    assert_eq!(shells.cumulative_shell3, 9_121);
    assert_eq!(shells.cumulative_norm12, 87_665);

    let rows = 32;
    let cols = 128;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.137).sin() + 0.5 * (i as f32 * 0.031).cos()) * 0.04)
        .collect();

    let mut hessian = vec![0.0f32; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let dist = i.abs_diff(j) as i32;
            hessian[i * cols + j] = 0.6f32.powi(dist);
        }
    }

    let cfg = E8QuantConfig::block_ldlq();
    let q_direct = quantize_e8_nvfp4(&weights, rows, cols, Some(&hessian), &cfg)
        .expect("direct E8 quantize succeeds");
    let factors = PrecomputedHessian::try_new(&hessian, cols, cfg.hessian_damp)
        .expect("Hessian factors succeed");
    let q_factored = quantize_e8_nvfp4_with_factors(&weights, rows, cols, &factors, &cfg)
        .expect("factored E8 quantize succeeds");

    assert_eq!(q_direct, q_factored);
    assert!((q_direct.bits_per_weight() - (2.50 + 32.0 / ((rows * cols) as f64))).abs() < 1e-9);

    let m = 4;
    let x: Vec<f32> = (0..m * cols)
        .map(|i| (i as f32 * 0.071).cos() * 0.5)
        .collect();
    let y = q_direct
        .gemm_w4a4_reference(&x, m)
        .expect("W4A4 GEMM reference succeeds");
    assert_eq!(y.len(), m * rows);
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
fn integration_sparse_nvfp4_eora_linear_space_equivalence() {
    let rows = 48;
    let cols = 128;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let r = i / cols;
            let c = i % cols;
            let low_rank = ((r as f32 * 0.21).sin() * (c as f32 * 0.11).cos()) * 0.08;
            let detail = ((i as f32 * 1.73).sin()) * 0.02;
            low_rank + detail
        })
        .collect();

    let mut hessian = vec![0.0f32; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            hessian[i * cols + j] = 0.5f32.powi(i.abs_diff(j) as i32);
        }
    }

    let cfg = SparseNvfp4Config::ldlq_with_eora(16);
    let sp_direct = quantize_sparse_nvfp4_with_eora(&weights, rows, cols, Some(&hessian), &cfg)
        .expect("direct sparse+EoRA succeeds");
    let factors =
        PrecomputedHessian::try_new(&hessian, cols, cfg.hessian_damp).expect("factors succeed");
    let sp_factored = quantize_sparse_nvfp4_with_factors(&weights, rows, cols, &factors, &cfg)
        .expect("factored sparse+EoRA succeeds");
    assert_eq!(sp_direct, sp_factored);

    let metrics = evaluate_quant_metrics(
        &weights,
        &sp_direct.dequantize_effective_f32(),
        rows,
        cols,
        Some(&hessian),
        sp_direct.bits_per_weight(),
    );
    assert!(
        metrics.hessian_sqnr_db > 13.0,
        "expected H-SQNR > 13 dB, got {:.2} dB",
        metrics.hessian_sqnr_db
    );

    // Check validation errors on malformed shapes
    assert!(matches!(
        quantize_e8_nvfp4(&weights[0..30], 3, 10, None, &E8QuantConfig::new()),
        Err(E8Nvfp4Error::InvalidDimensions { rows: 3, cols: 10 })
    ));
    assert!(matches!(
        quantize_sparse_nvfp4_with_eora(
            &weights[0..48],
            3,
            16,
            None,
            &SparseNvfp4Config::sparse_only()
        ),
        Err(SparseNvfp4Error::InvalidDimensions { rows: 3, cols: 16 })
    ));
}
