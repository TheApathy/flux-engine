// SPDX-License-Identifier: AGPL-3.0-only

// Qwen4-35B-A3B GDN uses the same runtime-shaped 128-wide recurrence as the
// Qwen3.8 / Flash-Next family (prefill, decode, multi-row verification,
// register-resident nosnap replay, and state snapshots).
#include "../../qwen3.8-27b/nvfp4/gated_delta_rule.cu"
