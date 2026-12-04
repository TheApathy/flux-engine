// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B shares the runtime-parameterized GDN gated RMSNorm + FP8/NVFP4
// epilogue kernels (`nv = 32`, `value_dim = 4096`, `conv_dim = 8192`).
#include "../../qwen3.8-flash-next/nvfp4/qwen4_gdn_norm_fp8.cu"
