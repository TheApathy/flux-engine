// SPDX-License-Identifier: AGPL-3.0-only
// HDIM=128 instantiation of `paged_decode_attn_turbo2` (shares the exact body
// and ABI of `paged_decode_attn_turbo2.cu`).

#define HDIM 128
#include "paged_decode_attn_turbo2.cu"
