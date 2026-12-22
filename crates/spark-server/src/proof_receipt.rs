// SPDX-License-Identifier: AGPL-3.0-only

//! End-to-end proof-carrying inference receipts (`flux.inference_receipt.v1`).
//!
//! Streams per-token attestations (token ID, grammar FSM admission, BF16-exactness margin
//! certification, and speculative acceptance) into an incremental SHA-256 transcript and
//! seals every metadata and summary field into a deterministic, platform-independent
//! [`InferenceProofReceipt`] verified by [`verify_inference_receipt`].

use std::fmt;

use ring::digest::{Context as Sha256Context, SHA256};
use serde::{Deserialize, Serialize};
use spark_runtime::sampler::margin_cert::MarginCertDecision;
use spark_runtime::sampler::progressive_exact::ProgressiveStepOutcome;
use thiserror::Error;

/// Canonical schema identifier for v1 proof-carrying inference receipts.
pub const INFERENCE_RECEIPT_SCHEMA_V1: &str = "flux.inference_receipt.v1";

/// Domain separation prefix for the incremental token-transcript hash.
const TRANSCRIPT_DOMAIN_TAG: &[u8] = b"flux.inference_receipt.v1.transcript\0";

/// Domain separation prefix for the canonical whole-receipt hash.
const RECEIPT_DOMAIN_TAG: &[u8] = b"flux.inference_receipt.v1.canonical\0";

/// Domain separation prefix for binding a base weight Merkle root to an EYM spike sidecar.
const WEIGHT_EYM_BINDING_DOMAIN_TAG: &[u8] = b"flux.weight_eym_binding.v1\0";

/// Domain separation prefix for binding a Plane-0 quantized weight Merkle root to a
/// Plane-1 exact BF16 residual Merkle root.
const PROGRESSIVE_BF16_BINDING_DOMAIN_TAG: &[u8] = b"flux.progressive_bf16_binding.v1\0";

/// Expected character length of a lowercase hexadecimal SHA-256 digest.
const SHA256_HEX_LEN: usize = 64;

/// Per-token grammar FSM admission outcome recorded in the proof transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GrammarAdmission {
    /// No grammar FSM was active for this token (unconstrained decoding).
    Unconstrained = 0,
    /// An active grammar FSM explicitly admitted this token before emission.
    Admitted = 1,
    /// An active grammar FSM rejected or failed to verify this token.
    Rejected = 2,
}

impl GrammarAdmission {
    /// Canonical single-byte wire encoding hashed into `token_transcript_sha256`.
    #[inline]
    #[must_use]
    pub const fn as_transcript_byte(self) -> u8 {
        self as u8
    }
}

/// Per-token BF16-exactness margin certification outcome recorded in the proof transcript.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TokenMarginOutcome {
    /// Greedy argmax provably matches BF16 with the given certified logit error radius `B_t`.
    CertifiedBf16Exact {
        /// Certified logit `l_inf` error radius upper bound `B_t` (`>= 0.0`, finite).
        error_radius_upper: f64,
    },
    /// Finite margin did not exceed `2 * B_t`; precision refinement was requested.
    NeedsRefinement {
        /// Certified logit `l_inf` error radius upper bound `B_t` (`>= 0.0`, finite).
        error_radius_upper: f64,
    },
    /// Margin certification could not be established (stochastic decode or invalid inputs).
    Uncertifiable,
}

impl TokenMarginOutcome {
    /// Canonical single-byte wire encoding hashed into `token_transcript_sha256`.
    #[inline]
    #[must_use]
    pub const fn as_transcript_byte(self) -> u8 {
        match self {
            Self::Uncertifiable => 0,
            Self::CertifiedBf16Exact { .. } => 1,
            Self::NeedsRefinement { .. } => 2,
        }
    }

    /// Normalize non-finite or negative radii fail-closed to [`Self::Uncertifiable`]
    /// and canonicalize `-0.0` to `+0.0`.
    #[inline]
    fn sanitize(self) -> Self {
        match self {
            Self::CertifiedBf16Exact { error_radius_upper }
                if error_radius_upper.is_finite() && error_radius_upper >= 0.0 =>
            {
                Self::CertifiedBf16Exact {
                    error_radius_upper: canonical_nonneg_f64(error_radius_upper),
                }
            }
            Self::NeedsRefinement { error_radius_upper }
                if error_radius_upper.is_finite() && error_radius_upper >= 0.0 =>
            {
                Self::NeedsRefinement {
                    error_radius_upper: canonical_nonneg_f64(error_radius_upper),
                }
            }
            _ => Self::Uncertifiable,
        }
    }
}

impl From<MarginCertDecision> for TokenMarginOutcome {
    #[inline]
    fn from(decision: MarginCertDecision) -> Self {
        match decision {
            MarginCertDecision::CertifiedBf16Exact {
                error_radius_upper, ..
            } => Self::CertifiedBf16Exact { error_radius_upper }.sanitize(),
            MarginCertDecision::NeedsRefinement {
                error_radius_upper, ..
            } => Self::NeedsRefinement { error_radius_upper }.sanitize(),
            MarginCertDecision::Uncertifiable => Self::Uncertifiable,
        }
    }
}

/// Whether an emitted token came directly from target decoding or speculative acceptance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenProvenance {
    /// Emitted directly by the target model forward pass.
    TargetDirect,
    /// Drafted by a speculative proposer and accepted by the target verifier.
    SpeculativeAccepted,
}

/// Single-token attestation streamed into [`ProofReceiptBuilder::record_token`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenAttestation {
    /// Vocabulary token ID emitted at this step.
    pub token_id: u32,
    /// Grammar FSM admission outcome for this step.
    pub grammar: GrammarAdmission,
    /// BF16-exactness margin certification outcome for this step.
    pub margin: TokenMarginOutcome,
    /// Target-direct vs. speculative-accepted provenance.
    pub provenance: TokenProvenance,
}

/// Self-verifying end-to-end cryptographic receipt for a single inference response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceProofReceipt {
    /// Fixed schema tag (`"flux.inference_receipt.v1"`).
    pub schema: String,
    /// Identifier of the served model checkpoint.
    pub model_id: String,
    /// Optional Merkle root from `weights.cert.json` when certified weights are loaded.
    pub weight_merkle_root: Option<String>,
    /// Optional SHA-256 hex digest of the active compiled grammar FSM / JSON schema.
    pub grammar_fsm_sha256: Option<String>,
    /// Total number of output tokens covered by this receipt.
    pub token_count: u64,
    /// Domain-separated incremental SHA-256 over all `(step_idx, token_id, grammar, margin)` frames.
    pub token_transcript_sha256: String,
    /// Fail-closed `true` iff grammar was active from step 0 and every emitted token passed FSM admission.
    pub all_tokens_grammar_admitted: bool,
    /// Number of tokens mathematically certified BF16-exact.
    pub certified_bf16_exact_tokens: u64,
    /// Number of tokens whose finite margin did not exceed `2 * B_t`.
    pub needs_refinement_tokens: u64,
    /// Number of tokens whose BF16-exactness could not be certified.
    pub uncertifiable_tokens: u64,
    /// Maximum certified logit `l_inf` error radius upper bound observed across the response.
    pub max_logit_error_radius_upper: f64,
    /// Number of emitted tokens accepted from speculative drafting.
    pub speculative_accepted_tokens: u64,
    /// Optional name of the speculative draft method (e.g., `"dflash"`, `"mtp"`, `"rest"`).
    pub speculative_draft_method: Option<String>,
    /// Canonical SHA-256 over every field above, encoding `f64` via IEEE-754 `to_bits()`.
    pub receipt_sha256: String,
}

impl InferenceProofReceipt {
    /// Verify all structural invariants and the canonical SHA-256 digest of this receipt.
    ///
    /// # Errors
    /// Returns a [`ProofReceiptError`] if any invariant or digest check fails.
    pub fn verify(&self) -> Result<(), ProofReceiptError> {
        verify_inference_receipt(self)
    }
}

/// Failure modes reported by [`verify_inference_receipt`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProofReceiptError {
    /// `schema` does not match `"flux.inference_receipt.v1"`.
    #[error("unsupported inference receipt schema: expected {expected:?}, got {actual:?}")]
    SchemaMismatch {
        /// Expected canonical schema string.
        expected: &'static str,
        /// Observed schema string on the receipt.
        actual: String,
    },
    /// `token_transcript_sha256` is not a 64-character lowercase hex digest.
    #[error("token_transcript_sha256 is not a valid 64-char lowercase hex SHA-256 digest")]
    InvalidTranscriptDigest,
    /// `receipt_sha256` is not a 64-character lowercase hex digest.
    #[error("receipt_sha256 is not a valid 64-char lowercase hex SHA-256 digest")]
    InvalidReceiptDigest,
    /// An optional metadata field carried an empty string instead of `None`.
    #[error("optional receipt field `{field}` must not be an empty string")]
    EmptyOptionalField {
        /// Name of the offending optional field.
        field: &'static str,
    },
    /// `certified + needs_refinement + uncertifiable` overflowed or did not equal `token_count`.
    #[error(
        "margin token counts do not sum to token_count ({certified} + {needs_refinement} + {uncertifiable} != {token_count})"
    )]
    TokenCountConservation {
        /// Reported total tokens.
        token_count: u64,
        /// Reported BF16-exact certified count.
        certified: u64,
        /// Reported refinement-needed count.
        needs_refinement: u64,
        /// Reported uncertifiable count.
        uncertifiable: u64,
    },
    /// `speculative_accepted_tokens` exceeded `token_count`.
    #[error(
        "speculative_accepted_tokens ({speculative_accepted}) exceeds token_count ({token_count})"
    )]
    SpeculativeCountExceedsTotal {
        /// Reported speculative accepted count.
        speculative_accepted: u64,
        /// Reported total token count.
        token_count: u64,
    },
    /// `max_logit_error_radius_upper` is `NaN`, infinite, negative, or `-0.0`.
    #[error("max_logit_error_radius_upper must be finite and non-negative (got {value})")]
    InvalidErrorRadius {
        /// Formatted invalid float value.
        value: String,
    },
    /// `all_tokens_grammar_admitted` is `true` while `grammar_fsm_sha256` is absent.
    #[error("all_tokens_grammar_admitted cannot be true without grammar_fsm_sha256")]
    GrammarAdmittedWithoutFsm,
    /// Recomputed canonical SHA-256 did not match `receipt_sha256` (tampered field).
    #[error("receipt_sha256 mismatch: receipt contents were modified or forged")]
    DigestMismatch,
    /// A weight Merkle root or sidecar/residual digest was not a valid 64-char lowercase hex SHA-256.
    #[error("weight binding field `{field}` is not a valid 64-char lowercase hex SHA-256 digest")]
    InvalidWeightBindingDigest {
        /// Name of the offending digest field (e.g., `"base_weight_merkle_root"`,
        /// `"eym_sidecar_sha256"`, `"plane0_merkle_root"`, or `"plane1_merkle_root"`).
        field: &'static str,
    },
}

/// Streaming, zero-copy incremental builder for [`InferenceProofReceipt`].
///
/// Hashes each emitted token directly into a `ring::digest::Context` without buffering
/// the token history in memory.
#[derive(Clone)]
pub struct ProofReceiptBuilder {
    model_id: String,
    weight_merkle_root: Option<String>,
    grammar_fsm_sha256: Option<String>,
    grammar_active_from_start: bool,
    any_token_not_grammar_admitted: bool,
    token_count: u64,
    transcript_ctx: Sha256Context,
    certified_bf16_exact_tokens: u64,
    needs_refinement_tokens: u64,
    uncertifiable_tokens: u64,
    max_logit_error_radius_upper: f64,
    speculative_accepted_tokens: u64,
    speculative_draft_method: Option<String>,
}

impl fmt::Debug for ProofReceiptBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProofReceiptBuilder")
            .field("model_id", &self.model_id)
            .field("weight_merkle_root", &self.weight_merkle_root)
            .field("grammar_fsm_sha256", &self.grammar_fsm_sha256)
            .field("token_count", &self.token_count)
            .field(
                "all_tokens_grammar_admitted",
                &self.is_all_grammar_admitted(),
            )
            .field(
                "certified_bf16_exact_tokens",
                &self.certified_bf16_exact_tokens,
            )
            .field("needs_refinement_tokens", &self.needs_refinement_tokens)
            .field("uncertifiable_tokens", &self.uncertifiable_tokens)
            .field(
                "max_logit_error_radius_upper",
                &self.max_logit_error_radius_upper,
            )
            .field(
                "speculative_accepted_tokens",
                &self.speculative_accepted_tokens,
            )
            .field("speculative_draft_method", &self.speculative_draft_method)
            .field("transcript_ctx", &"<sha256-streaming-ctx>")
            .finish()
    }
}

impl ProofReceiptBuilder {
    /// Start a new streaming proof receipt for `model_id`.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        let mut transcript_ctx = Sha256Context::new(&SHA256);
        transcript_ctx.update(TRANSCRIPT_DOMAIN_TAG);
        Self {
            model_id: model_id.into(),
            weight_merkle_root: None,
            grammar_fsm_sha256: None,
            grammar_active_from_start: false,
            any_token_not_grammar_admitted: false,
            token_count: 0,
            transcript_ctx,
            certified_bf16_exact_tokens: 0,
            needs_refinement_tokens: 0,
            uncertifiable_tokens: 0,
            max_logit_error_radius_upper: 0.0,
            speculative_accepted_tokens: 0,
            speculative_draft_method: None,
        }
    }

    /// Bind the loaded checkpoint's `weights.cert.json` Merkle root (empty strings map to `None`).
    pub fn weight_merkle_root(&mut self, root: impl Into<String>) -> &mut Self {
        let root = root.into();
        self.weight_merkle_root = (!root.is_empty()).then_some(root);
        self
    }

    /// Bind a certified checkpoint weight Merkle root and optional EYM spike sidecar SHA-256.
    ///
    /// - When `eym_sidecar_sha256` is `None`, binds `weight_merkle_root` directly (empty maps to `None`).
    /// - When `eym_sidecar_sha256` is `Some(sidecar)`, cryptographically commits to BOTH digests via
    ///   [`compute_combined_weight_root`]; if either digest is not a valid 64-char lowercase hex
    ///   SHA-256, fails closed by clearing `weight_merkle_root` to `None`.
    pub fn bind_certified_profile(
        &mut self,
        weight_merkle_root: impl Into<String>,
        eym_sidecar_sha256: Option<&str>,
    ) -> &mut Self {
        let base_root = weight_merkle_root.into();
        match eym_sidecar_sha256 {
            None => self.weight_merkle_root(base_root),
            Some(sidecar) => {
                self.weight_merkle_root = compute_combined_weight_root(&base_root, sidecar).ok();
                self
            }
        }
    }

    /// Bind the active compiled grammar FSM / JSON schema SHA-256 digest.
    ///
    /// Empty strings clear the digest (fail-closed). Enabling a grammar after tokens have
    /// already been emitted cannot retroactively mark prior tokens as grammar-admitted.
    pub fn grammar_fsm_sha256(&mut self, digest: impl Into<String>) -> &mut Self {
        let digest = digest.into();
        if digest.is_empty() {
            self.grammar_fsm_sha256 = None;
            self.grammar_active_from_start = false;
        } else {
            if self.token_count == 0 {
                self.grammar_active_from_start = true;
            }
            self.grammar_fsm_sha256 = Some(digest);
        }
        self
    }

    /// Bind the speculative draft method name (empty strings map to `None`).
    pub fn speculative_draft_method(&mut self, method: impl Into<String>) -> &mut Self {
        let method = method.into();
        self.speculative_draft_method = (!method.is_empty()).then_some(method);
        self
    }

    /// Current number of tokens recorded into the transcript.
    #[inline]
    #[must_use]
    pub const fn token_count(&self) -> u64 {
        self.token_count
    }

    /// Stream one emitted token attestation into the incremental SHA-256 transcript and counters.
    pub fn record_token(&mut self, attestation: TokenAttestation) -> &mut Self {
        let Some(next_count) = self.token_count.checked_add(1) else {
            return self;
        };
        let step_idx = self.token_count;
        let margin = attestation.margin.sanitize();

        // Fixed 14-byte little-endian frame: (step_idx: u64, token_id: u32, grammar: u8, margin: u8)
        let mut frame = [0u8; 14];
        frame[0..8].copy_from_slice(&step_idx.to_le_bytes());
        frame[8..12].copy_from_slice(&attestation.token_id.to_le_bytes());
        frame[12] = attestation.grammar.as_transcript_byte();
        frame[13] = margin.as_transcript_byte();
        self.transcript_ctx.update(&frame);

        self.token_count = next_count;

        if !self.grammar_active_from_start || attestation.grammar != GrammarAdmission::Admitted {
            self.any_token_not_grammar_admitted = true;
        }

        match margin {
            TokenMarginOutcome::CertifiedBf16Exact { error_radius_upper } => {
                self.certified_bf16_exact_tokens += 1;
                if error_radius_upper > self.max_logit_error_radius_upper {
                    self.max_logit_error_radius_upper = error_radius_upper;
                }
            }
            TokenMarginOutcome::NeedsRefinement { error_radius_upper } => {
                self.needs_refinement_tokens += 1;
                if error_radius_upper > self.max_logit_error_radius_upper {
                    self.max_logit_error_radius_upper = error_radius_upper;
                }
            }
            TokenMarginOutcome::Uncertifiable => {
                self.uncertifiable_tokens += 1;
            }
        }

        if attestation.provenance == TokenProvenance::SpeculativeAccepted {
            self.speculative_accepted_tokens += 1;
        }

        self
    }

    /// Stream one decoding step directly from a [`MarginCertDecision`] into the receipt.
    ///
    /// Fails closed to [`TokenMarginOutcome::Uncertifiable`] if `decision` claims
    /// [`MarginCertDecision::CertifiedBf16Exact`] for a different token ID than `token_id`
    /// (e.g. when a grammar constraint or stochastic sampler overrode the greedy argmax).
    pub fn record_certified_step(
        &mut self,
        token_id: u32,
        grammar: GrammarAdmission,
        decision: MarginCertDecision,
        provenance: TokenProvenance,
    ) -> &mut Self {
        let margin = match decision {
            MarginCertDecision::CertifiedBf16Exact {
                token_id: certified_id,
                error_radius_upper,
                ..
            } if certified_id == token_id => {
                TokenMarginOutcome::CertifiedBf16Exact { error_radius_upper }
            }
            MarginCertDecision::CertifiedBf16Exact { .. } => TokenMarginOutcome::Uncertifiable,
            other => TokenMarginOutcome::from(other),
        };
        self.record_token(TokenAttestation {
            token_id,
            grammar,
            margin,
            provenance,
        })
    }

    /// Stream one Progressive Exactness ("Anytime BF16") step into the receipt.
    ///
    /// - [`ProgressiveStepOutcome::CertifiedPlane0Exact`] records the certified Plane-0 token with
    ///   its proven `error_radius_upper`.
    /// - [`ProgressiveStepOutcome::EscalatedToPlane1Exact`] records `exact_token_id` as
    ///   [`TokenMarginOutcome::CertifiedBf16Exact`] with `error_radius_upper: 0.0`, because
    ///   Plane-1 exact BF16 recomputation ran directly.
    /// - [`ProgressiveStepOutcome::UnverifiedPlane0Fallback`] fails closed to
    ///   [`TokenMarginOutcome::Uncertifiable`].
    pub fn record_progressive_step(
        &mut self,
        grammar: GrammarAdmission,
        outcome: ProgressiveStepOutcome,
        provenance: TokenProvenance,
    ) -> &mut Self {
        let (token_id, margin) = match outcome {
            ProgressiveStepOutcome::CertifiedPlane0Exact {
                token_id,
                error_radius_upper,
                ..
            } => (
                token_id,
                TokenMarginOutcome::CertifiedBf16Exact { error_radius_upper },
            ),
            ProgressiveStepOutcome::EscalatedToPlane1Exact { exact_token_id, .. } => (
                exact_token_id,
                TokenMarginOutcome::CertifiedBf16Exact {
                    error_radius_upper: 0.0,
                },
            ),
            ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id } => {
                (token_id, TokenMarginOutcome::Uncertifiable)
            }
        };
        self.record_token(TokenAttestation {
            token_id,
            grammar,
            margin,
            provenance,
        })
    }

    /// Produce a sealed [`InferenceProofReceipt`] without consuming the streaming builder.
    #[must_use]
    pub fn snapshot(&self) -> InferenceProofReceipt {
        self.clone().finish()
    }

    /// Finalize the incremental transcript and seal the canonical [`InferenceProofReceipt`].
    #[must_use]
    pub fn finish(self) -> InferenceProofReceipt {
        let all_tokens_grammar_admitted = self.is_all_grammar_admitted();
        let token_transcript_sha256 = encode_lower_hex(self.transcript_ctx.finish().as_ref());

        let mut receipt = InferenceProofReceipt {
            schema: INFERENCE_RECEIPT_SCHEMA_V1.to_owned(),
            model_id: self.model_id,
            weight_merkle_root: self.weight_merkle_root,
            grammar_fsm_sha256: self.grammar_fsm_sha256,
            token_count: self.token_count,
            token_transcript_sha256,
            all_tokens_grammar_admitted,
            certified_bf16_exact_tokens: self.certified_bf16_exact_tokens,
            needs_refinement_tokens: self.needs_refinement_tokens,
            uncertifiable_tokens: self.uncertifiable_tokens,
            max_logit_error_radius_upper: canonical_nonneg_f64(self.max_logit_error_radius_upper),
            speculative_accepted_tokens: self.speculative_accepted_tokens,
            speculative_draft_method: self.speculative_draft_method,
            receipt_sha256: String::new(),
        };
        receipt.receipt_sha256 = compute_receipt_sha256(&receipt);
        receipt
    }

    #[inline]
    fn is_all_grammar_admitted(&self) -> bool {
        self.grammar_fsm_sha256.is_some()
            && self.grammar_active_from_start
            && !self.any_token_not_grammar_admitted
    }
}

/// Compute the lowercase hex SHA-256 digest of an arbitrary byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&SHA256, bytes);
    encode_lower_hex(digest.as_ref())
}

/// Compute a domain-separated SHA-256 committing to BOTH a base weight Merkle root and an
/// attached EYM spike sidecar digest.
///
/// Computes `SHA-256("flux.weight_eym_binding.v1\0" || base_weight_merkle_root || "\0" || eym_sidecar_sha256)`
/// and returns a 64-character lowercase hex digest.
///
/// # Errors
/// Returns [`ProofReceiptError::InvalidWeightBindingDigest`] if either input is not a valid
/// 64-character lowercase hexadecimal SHA-256 digest.
pub fn compute_combined_weight_root(
    base_weight_merkle_root: &str,
    eym_sidecar_sha256: &str,
) -> Result<String, ProofReceiptError> {
    if !is_lower_hex_sha256(base_weight_merkle_root) {
        return Err(ProofReceiptError::InvalidWeightBindingDigest {
            field: "base_weight_merkle_root",
        });
    }
    if !is_lower_hex_sha256(eym_sidecar_sha256) {
        return Err(ProofReceiptError::InvalidWeightBindingDigest {
            field: "eym_sidecar_sha256",
        });
    }

    let mut ctx = Sha256Context::new(&SHA256);
    ctx.update(WEIGHT_EYM_BINDING_DOMAIN_TAG);
    ctx.update(base_weight_merkle_root.as_bytes());
    ctx.update(b"\0");
    ctx.update(eym_sidecar_sha256.as_bytes());
    Ok(encode_lower_hex(ctx.finish().as_ref()))
}

/// Compute a domain-separated SHA-256 committing to BOTH a Plane-0 quantized weight Merkle root
/// and a Plane-1 lossless BF16 residual Merkle root.
///
/// Computes `SHA-256("flux.progressive_bf16_binding.v1\0" || plane0_merkle_root || "\0" || plane1_merkle_root)`
/// and returns a 64-character lowercase hex digest.
///
/// # Errors
/// Returns [`ProofReceiptError::InvalidWeightBindingDigest`] if either input is not a valid
/// 64-character lowercase hexadecimal SHA-256 digest.
pub fn compute_progressive_weight_root(
    plane0_merkle_root: &str,
    plane1_merkle_root: &str,
) -> Result<String, ProofReceiptError> {
    if !is_lower_hex_sha256(plane0_merkle_root) {
        return Err(ProofReceiptError::InvalidWeightBindingDigest {
            field: "plane0_merkle_root",
        });
    }
    if !is_lower_hex_sha256(plane1_merkle_root) {
        return Err(ProofReceiptError::InvalidWeightBindingDigest {
            field: "plane1_merkle_root",
        });
    }

    let mut ctx = Sha256Context::new(&SHA256);
    ctx.update(PROGRESSIVE_BF16_BINDING_DOMAIN_TAG);
    ctx.update(plane0_merkle_root.as_bytes());
    ctx.update(b"\0");
    ctx.update(plane1_merkle_root.as_bytes());
    Ok(encode_lower_hex(ctx.finish().as_ref()))
}

/// Compute the canonical deterministic SHA-256 over every content field of `receipt`.
///
/// Uses length-prefixed UTF-8 strings, explicit `0`/`1` option presence tags, fixed
/// little-endian integers, and IEEE-754 `f64::to_bits()` encoding so the hash is 100%
/// deterministic and platform-independent.
#[must_use]
pub fn compute_receipt_sha256(receipt: &InferenceProofReceipt) -> String {
    let mut ctx = Sha256Context::new(&SHA256);
    ctx.update(RECEIPT_DOMAIN_TAG);

    update_str(&mut ctx, &receipt.schema);
    update_str(&mut ctx, &receipt.model_id);
    update_opt_str(&mut ctx, receipt.weight_merkle_root.as_deref());
    update_opt_str(&mut ctx, receipt.grammar_fsm_sha256.as_deref());
    ctx.update(&receipt.token_count.to_le_bytes());
    update_str(&mut ctx, &receipt.token_transcript_sha256);
    ctx.update(&[u8::from(receipt.all_tokens_grammar_admitted)]);
    ctx.update(&receipt.certified_bf16_exact_tokens.to_le_bytes());
    ctx.update(&receipt.needs_refinement_tokens.to_le_bytes());
    ctx.update(&receipt.uncertifiable_tokens.to_le_bytes());
    ctx.update(&receipt.max_logit_error_radius_upper.to_bits().to_le_bytes());
    ctx.update(&receipt.speculative_accepted_tokens.to_le_bytes());
    update_opt_str(&mut ctx, receipt.speculative_draft_method.as_deref());

    encode_lower_hex(ctx.finish().as_ref())
}

/// Verify all invariants and the canonical SHA-256 digest of an [`InferenceProofReceipt`].
///
/// Checks:
/// 1. `schema == "flux.inference_receipt.v1"`.
/// 2. `token_transcript_sha256` and `receipt_sha256` are valid 64-char lowercase hex digests.
/// 3. Optional string fields are never empty (`Some("")`).
/// 4. Arithmetic conservation: `certified + needs_refinement + uncertifiable == token_count` (overflow-safe).
/// 5. Speculative bound: `speculative_accepted_tokens <= token_count`.
/// 6. Finite, non-negative `max_logit_error_radius_upper` (rejecting `NaN`, `±Inf`, `< 0`, and `-0.0`).
/// 7. Fail-closed grammar invariant: `all_tokens_grammar_admitted` requires `grammar_fsm_sha256.is_some()`.
/// 8. Constant-time equality between recomputed canonical SHA-256 and `receipt.receipt_sha256`.
///
/// # Errors
/// Returns a [`ProofReceiptError`] describing the first violated invariant or digest mismatch.
pub fn verify_inference_receipt(receipt: &InferenceProofReceipt) -> Result<(), ProofReceiptError> {
    if receipt.schema != INFERENCE_RECEIPT_SCHEMA_V1 {
        return Err(ProofReceiptError::SchemaMismatch {
            expected: INFERENCE_RECEIPT_SCHEMA_V1,
            actual: receipt.schema.clone(),
        });
    }

    if !is_lower_hex_sha256(&receipt.token_transcript_sha256) {
        return Err(ProofReceiptError::InvalidTranscriptDigest);
    }
    if !is_lower_hex_sha256(&receipt.receipt_sha256) {
        return Err(ProofReceiptError::InvalidReceiptDigest);
    }

    if receipt.weight_merkle_root.as_deref() == Some("") {
        return Err(ProofReceiptError::EmptyOptionalField {
            field: "weight_merkle_root",
        });
    }
    if receipt.grammar_fsm_sha256.as_deref() == Some("") {
        return Err(ProofReceiptError::EmptyOptionalField {
            field: "grammar_fsm_sha256",
        });
    }
    if receipt.speculative_draft_method.as_deref() == Some("") {
        return Err(ProofReceiptError::EmptyOptionalField {
            field: "speculative_draft_method",
        });
    }

    let margin_sum = receipt
        .certified_bf16_exact_tokens
        .checked_add(receipt.needs_refinement_tokens)
        .and_then(|partial| partial.checked_add(receipt.uncertifiable_tokens));
    if margin_sum != Some(receipt.token_count) {
        return Err(ProofReceiptError::TokenCountConservation {
            token_count: receipt.token_count,
            certified: receipt.certified_bf16_exact_tokens,
            needs_refinement: receipt.needs_refinement_tokens,
            uncertifiable: receipt.uncertifiable_tokens,
        });
    }

    if receipt.speculative_accepted_tokens > receipt.token_count {
        return Err(ProofReceiptError::SpeculativeCountExceedsTotal {
            speculative_accepted: receipt.speculative_accepted_tokens,
            token_count: receipt.token_count,
        });
    }

    let radius = receipt.max_logit_error_radius_upper;
    if !radius.is_finite() || radius < 0.0 || radius.is_sign_negative() {
        return Err(ProofReceiptError::InvalidErrorRadius {
            value: radius.to_string(),
        });
    }

    if receipt.all_tokens_grammar_admitted && receipt.grammar_fsm_sha256.is_none() {
        return Err(ProofReceiptError::GrammarAdmittedWithoutFsm);
    }

    let expected = compute_receipt_sha256(receipt);
    if !ct_digest_eq(&expected, &receipt.receipt_sha256) {
        return Err(ProofReceiptError::DigestMismatch);
    }

    Ok(())
}

#[inline]
fn canonical_nonneg_f64(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn update_str(ctx: &mut Sha256Context, value: &str) {
    let bytes = value.as_bytes();
    ctx.update(&(bytes.len() as u64).to_le_bytes());
    ctx.update(bytes);
}

fn update_opt_str(ctx: &mut Sha256Context, value: Option<&str>) {
    match value {
        None => ctx.update(&[0u8]),
        Some(s) => {
            ctx.update(&[1u8]);
            update_str(ctx, s);
        }
    }
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == SHA256_HEX_LEN
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Non-short-circuiting constant-time comparison for equal-length hex digests.
fn ct_digest_eq(expected: &str, actual: &str) -> bool {
    let a = expected.as_bytes();
    let b = actual.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<InferenceProofReceipt>();
    assert_send_sync::<ProofReceiptBuilder>();
    assert_send_sync::<ProofReceiptError>();
    assert_send_sync::<TokenAttestation>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::sampler::margin_cert::certify_greedy_argmax;

    fn sample_verified_receipt() -> InferenceProofReceipt {
        let mut builder = ProofReceiptBuilder::new("qwen3.6-27b-nvfp4");
        builder
            .weight_merkle_root(sha256_hex(b"weights.cert.json::merkle-root"))
            .grammar_fsm_sha256(sha256_hex(b"json-schema::tool-call-v1"))
            .speculative_draft_method("dflash");

        let d0 = certify_greedy_argmax(101, 8.0, 2.0, 0.25);
        let d1 = certify_greedy_argmax(202, 3.0, 2.8, 0.40);
        let d2 = certify_greedy_argmax(303, f32::NAN, 1.0, 0.10);

        builder
            .record_token(TokenAttestation {
                token_id: 101,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::from(d0),
                provenance: TokenProvenance::SpeculativeAccepted,
            })
            .record_token(TokenAttestation {
                token_id: 202,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::from(d1),
                provenance: TokenProvenance::TargetDirect,
            })
            .record_token(TokenAttestation {
                token_id: 303,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::from(d2),
                provenance: TokenProvenance::SpeculativeAccepted,
            });

        builder.finish()
    }

    #[test]
    fn streaming_builder_produces_verified_deterministic_receipt() {
        let r1 = sample_verified_receipt();
        let r2 = sample_verified_receipt();

        assert_eq!(r1, r2);
        assert_eq!(r1.schema, INFERENCE_RECEIPT_SCHEMA_V1);
        assert_eq!(r1.token_count, 3);
        assert!(r1.all_tokens_grammar_admitted);
        assert_eq!(r1.certified_bf16_exact_tokens, 1);
        assert_eq!(r1.needs_refinement_tokens, 1);
        assert_eq!(r1.uncertifiable_tokens, 1);
        assert_eq!(r1.speculative_accepted_tokens, 2);
        assert!((r1.max_logit_error_radius_upper - 0.40).abs() < 1e-12);
        assert_eq!(r1.token_transcript_sha256.len(), 64);
        assert_eq!(r1.receipt_sha256.len(), 64);
        assert_eq!(verify_inference_receipt(&r1), Ok(()));
        assert_eq!(r1.verify(), Ok(()));
    }

    #[test]
    fn snapshot_matches_finish_without_consuming_builder() {
        let mut builder = ProofReceiptBuilder::new("demo-model");
        builder.record_token(TokenAttestation {
            token_id: 7,
            grammar: GrammarAdmission::Unconstrained,
            margin: TokenMarginOutcome::CertifiedBf16Exact {
                error_radius_upper: 0.125,
            },
            provenance: TokenProvenance::TargetDirect,
        });
        let snap = builder.snapshot();
        assert_eq!(verify_inference_receipt(&snap), Ok(()));
        assert_eq!(snap.token_count, 1);
        assert!(!snap.all_tokens_grammar_admitted);

        let finished = builder.finish();
        assert_eq!(snap, finished);
    }

    #[test]
    fn grammar_admission_is_strictly_fail_closed() {
        // 1. Unconstrained: no grammar FSM -> false even if token claims Admitted
        let mut b1 = ProofReceiptBuilder::new("m");
        b1.record_token(TokenAttestation {
            token_id: 1,
            grammar: GrammarAdmission::Admitted,
            margin: TokenMarginOutcome::Uncertifiable,
            provenance: TokenProvenance::TargetDirect,
        });
        let r1 = b1.finish();
        assert!(!r1.all_tokens_grammar_admitted);
        assert_eq!(verify_inference_receipt(&r1), Ok(()));

        // 2. Grammar active, one rejected token -> latches to false
        let mut b2 = ProofReceiptBuilder::new("m");
        b2.grammar_fsm_sha256(sha256_hex(b"g1"))
            .record_token(TokenAttestation {
                token_id: 1,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::Uncertifiable,
                provenance: TokenProvenance::TargetDirect,
            })
            .record_token(TokenAttestation {
                token_id: 2,
                grammar: GrammarAdmission::Rejected,
                margin: TokenMarginOutcome::Uncertifiable,
                provenance: TokenProvenance::TargetDirect,
            });
        let r2 = b2.finish();
        assert!(!r2.all_tokens_grammar_admitted);
        assert_eq!(verify_inference_receipt(&r2), Ok(()));

        // 3. Grammar bound late after step 0 -> remains false
        let mut b3 = ProofReceiptBuilder::new("m");
        b3.record_token(TokenAttestation {
            token_id: 1,
            grammar: GrammarAdmission::Admitted,
            margin: TokenMarginOutcome::Uncertifiable,
            provenance: TokenProvenance::TargetDirect,
        })
        .grammar_fsm_sha256(sha256_hex(b"late-grammar"));
        let r3 = b3.finish();
        assert!(!r3.all_tokens_grammar_admitted);
        assert_eq!(verify_inference_receipt(&r3), Ok(()));
    }

    #[test]
    fn transcript_hash_is_order_and_field_sensitive() {
        let build = |tokens: &[(u32, GrammarAdmission, TokenMarginOutcome)]| {
            let mut b = ProofReceiptBuilder::new("m");
            for &(id, g, m) in tokens {
                b.record_token(TokenAttestation {
                    token_id: id,
                    grammar: g,
                    margin: m,
                    provenance: TokenProvenance::TargetDirect,
                });
            }
            b.finish().token_transcript_sha256
        };

        let cert = TokenMarginOutcome::CertifiedBf16Exact {
            error_radius_upper: 0.1,
        };
        let refine = TokenMarginOutcome::NeedsRefinement {
            error_radius_upper: 0.1,
        };

        let h_ab = build(&[
            (1, GrammarAdmission::Admitted, cert),
            (2, GrammarAdmission::Admitted, cert),
        ]);
        let h_ba = build(&[
            (2, GrammarAdmission::Admitted, cert),
            (1, GrammarAdmission::Admitted, cert),
        ]);
        let h_grammar_diff = build(&[
            (1, GrammarAdmission::Rejected, cert),
            (2, GrammarAdmission::Admitted, cert),
        ]);
        let h_margin_diff = build(&[
            (1, GrammarAdmission::Admitted, refine),
            (2, GrammarAdmission::Admitted, cert),
        ]);

        assert_ne!(h_ab, h_ba);
        assert_ne!(h_ab, h_grammar_diff);
        assert_ne!(h_ab, h_margin_diff);
    }

    #[test]
    fn sanitize_fails_closed_on_nan_and_negative_error_radii() {
        let mut b = ProofReceiptBuilder::new("m");
        b.record_token(TokenAttestation {
            token_id: 1,
            grammar: GrammarAdmission::Unconstrained,
            margin: TokenMarginOutcome::CertifiedBf16Exact {
                error_radius_upper: f64::NAN,
            },
            provenance: TokenProvenance::TargetDirect,
        })
        .record_token(TokenAttestation {
            token_id: 2,
            grammar: GrammarAdmission::Unconstrained,
            margin: TokenMarginOutcome::NeedsRefinement {
                error_radius_upper: -0.5,
            },
            provenance: TokenProvenance::TargetDirect,
        })
        .record_token(TokenAttestation {
            token_id: 3,
            grammar: GrammarAdmission::Unconstrained,
            margin: TokenMarginOutcome::CertifiedBf16Exact {
                error_radius_upper: -0.0,
            },
            provenance: TokenProvenance::TargetDirect,
        });
        let r = b.finish();
        assert_eq!(r.certified_bf16_exact_tokens, 1);
        assert_eq!(r.needs_refinement_tokens, 0);
        assert_eq!(r.uncertifiable_tokens, 2);
        assert_eq!(r.max_logit_error_radius_upper.to_bits(), 0.0_f64.to_bits());
        assert_eq!(verify_inference_receipt(&r), Ok(()));
    }

    #[test]
    fn tamper_detection_catches_modification_of_every_single_field() {
        let base = sample_verified_receipt();

        // 1. schema
        let mut t = base.clone();
        t.schema = "flux.inference_receipt.v2".to_owned();
        assert!(matches!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::SchemaMismatch { .. })
        ));

        // 2. model_id
        let mut t = base.clone();
        t.model_id.push_str("-tampered");
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 3. weight_merkle_root (change value and remove)
        let mut t = base.clone();
        t.weight_merkle_root = Some(sha256_hex(b"other-weights"));
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );
        let mut t = base.clone();
        t.weight_merkle_root = None;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 4. grammar_fsm_sha256
        let mut t = base.clone();
        t.grammar_fsm_sha256 = Some(sha256_hex(b"other-grammar"));
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 5. token_count (also hits conservation check; test both raw tamper and re-balanced tamper)
        let mut t = base.clone();
        t.token_count += 1;
        assert!(matches!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::TokenCountConservation { .. })
        ));
        let mut t = base.clone();
        t.token_count += 1;
        t.uncertifiable_tokens += 1;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 6. token_transcript_sha256 (flip one hex char)
        let mut t = base.clone();
        let flipped = if t.token_transcript_sha256.starts_with('a') {
            "b"
        } else {
            "a"
        };
        t.token_transcript_sha256.replace_range(0..1, flipped);
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 7. all_tokens_grammar_admitted
        let mut t = base.clone();
        t.all_tokens_grammar_admitted = false;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 8, 9, 10. certified / needs_refinement / uncertifiable (rebalanced to keep sum == token_count)
        let mut t = base.clone();
        t.certified_bf16_exact_tokens += 1;
        t.needs_refinement_tokens -= 1;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        let mut t = base.clone();
        t.needs_refinement_tokens += 1;
        t.uncertifiable_tokens -= 1;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 11. max_logit_error_radius_upper (even a 1-ULP tweak!)
        let mut t = base.clone();
        t.max_logit_error_radius_upper = t.max_logit_error_radius_upper.next_up();
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 12. speculative_accepted_tokens
        let mut t = base.clone();
        t.speculative_accepted_tokens -= 1;
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 13. speculative_draft_method
        let mut t = base.clone();
        t.speculative_draft_method = Some("mtp".to_owned());
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );

        // 14. receipt_sha256 itself
        let mut t = base.clone();
        let flipped_sig = if t.receipt_sha256.ends_with('0') {
            "1"
        } else {
            "0"
        };
        t.receipt_sha256.replace_range(63..64, flipped_sig);
        assert_eq!(
            verify_inference_receipt(&t),
            Err(ProofReceiptError::DigestMismatch)
        );
    }

    #[test]
    fn verifier_rejects_forged_receipts_with_recomputed_hash_violating_invariants() {
        let base = sample_verified_receipt();

        // Arithmetic overflow in certified + needs_refinement + uncertifiable
        let mut forged = base.clone();
        forged.certified_bf16_exact_tokens = u64::MAX;
        forged.needs_refinement_tokens = 1;
        forged.uncertifiable_tokens = 0;
        forged.receipt_sha256 = compute_receipt_sha256(&forged);
        assert!(matches!(
            verify_inference_receipt(&forged),
            Err(ProofReceiptError::TokenCountConservation { .. })
        ));

        // speculative_accepted_tokens > token_count
        let mut forged = base.clone();
        forged.speculative_accepted_tokens = forged.token_count + 1;
        forged.receipt_sha256 = compute_receipt_sha256(&forged);
        assert!(matches!(
            verify_inference_receipt(&forged),
            Err(ProofReceiptError::SpeculativeCountExceedsTotal { .. })
        ));

        // Negative, -0.0, NaN, and +Inf error radii
        for bad_radius in [-1e-6, -0.0, f64::NAN, f64::INFINITY] {
            let mut forged = base.clone();
            forged.max_logit_error_radius_upper = bad_radius;
            forged.receipt_sha256 = compute_receipt_sha256(&forged);
            assert!(matches!(
                verify_inference_receipt(&forged),
                Err(ProofReceiptError::InvalidErrorRadius { .. })
            ));
        }

        // all_tokens_grammar_admitted = true without grammar_fsm_sha256
        let mut forged = base.clone();
        forged.grammar_fsm_sha256 = None;
        forged.all_tokens_grammar_admitted = true;
        forged.receipt_sha256 = compute_receipt_sha256(&forged);
        assert_eq!(
            verify_inference_receipt(&forged),
            Err(ProofReceiptError::GrammarAdmittedWithoutFsm)
        );

        // Non-lowercase or short hex digests
        let mut forged = base.clone();
        forged.token_transcript_sha256 = forged.token_transcript_sha256.to_uppercase();
        forged.receipt_sha256 = compute_receipt_sha256(&forged);
        assert_eq!(
            verify_inference_receipt(&forged),
            Err(ProofReceiptError::InvalidTranscriptDigest)
        );

        let mut forged = base.clone();
        forged.weight_merkle_root = Some(String::new());
        forged.receipt_sha256 = compute_receipt_sha256(&forged);
        assert_eq!(
            verify_inference_receipt(&forged),
            Err(ProofReceiptError::EmptyOptionalField {
                field: "weight_merkle_root"
            })
        );
    }

    #[test]
    fn json_round_trip_preserves_exact_f64_bits_and_verification() {
        let mut builder = ProofReceiptBuilder::new("gemma4-26b-a4b");
        builder
            .weight_merkle_root(sha256_hex(b"merkle-root"))
            .grammar_fsm_sha256(sha256_hex(b"grammar-fsm"))
            .speculative_draft_method("rest")
            .record_token(TokenAttestation {
                token_id: 42,
                grammar: GrammarAdmission::Admitted,
                margin: TokenMarginOutcome::CertifiedBf16Exact {
                    error_radius_upper: 1.0 / 3.0, // non-dyadic float to test exact decimal round-trip
                },
                provenance: TokenProvenance::SpeculativeAccepted,
            });
        let original = builder.finish();
        assert_eq!(verify_inference_receipt(&original), Ok(()));

        let json = serde_json::to_string_pretty(&original)
            .expect("InferenceProofReceipt must serialize to JSON");
        let parsed: InferenceProofReceipt =
            serde_json::from_str(&json).expect("InferenceProofReceipt must deserialize from JSON");

        assert_eq!(parsed, original);
        assert_eq!(
            parsed.max_logit_error_radius_upper.to_bits(),
            original.max_logit_error_radius_upper.to_bits()
        );
        assert_eq!(verify_inference_receipt(&parsed), Ok(()));
    }

    #[test]
    fn length_prefixing_prevents_field_boundary_hash_collisions() {
        let mut b1 = ProofReceiptBuilder::new("ab");
        b1.weight_merkle_root("c");
        let r1 = b1.finish();

        let mut b2 = ProofReceiptBuilder::new("a");
        b2.weight_merkle_root("bc");
        let r2 = b2.finish();

        assert_ne!(r1.receipt_sha256, r2.receipt_sha256);
    }

    #[test]
    fn compute_combined_weight_root_validates_determinism_order_and_hex() {
        let base_root = sha256_hex(b"meta-stock-qat-nvfp4-weights");
        let sidecar = sha256_hex(b"muse-glimmer-eym-spike-sidecar-v1");

        let combined_1 = compute_combined_weight_root(&base_root, &sidecar)
            .expect("valid 64-char lowercase hex digests must bind cleanly");
        let combined_2 = compute_combined_weight_root(&base_root, &sidecar)
            .expect("binding must be deterministic");
        assert_eq!(combined_1, combined_2);
        assert_eq!(combined_1.len(), 64);
        assert!(is_lower_hex_sha256(&combined_1));

        // Matches exact domain-separated specification:
        // SHA-256("flux.weight_eym_binding.v1\0" || base_root || "\0" || sidecar_sha256)
        let mut expected_preimage = Vec::new();
        expected_preimage.extend_from_slice(b"flux.weight_eym_binding.v1\0");
        expected_preimage.extend_from_slice(base_root.as_bytes());
        expected_preimage.push(0);
        expected_preimage.extend_from_slice(sidecar.as_bytes());
        assert_eq!(combined_1, sha256_hex(&expected_preimage));

        // Order-sensitive: swapping base and sidecar produces a distinct commitment
        let swapped = compute_combined_weight_root(&sidecar, &base_root)
            .expect("swapped valid digests must hash cleanly");
        assert_ne!(combined_1, swapped);
        assert_ne!(combined_1, base_root);
        assert_ne!(combined_1, sidecar);

        // Reject invalid hex on base_weight_merkle_root
        let bad_digests = [
            "",
            "deadbeef",
            &base_root.to_uppercase(),
            &format!("{base_root}0"),
            &base_root[..63],
            &format!("{}g", &base_root[..63]),
            &format!("{} ", &base_root[..63]),
        ];
        for bad in bad_digests {
            assert_eq!(
                compute_combined_weight_root(bad, &sidecar),
                Err(ProofReceiptError::InvalidWeightBindingDigest {
                    field: "base_weight_merkle_root"
                })
            );
            assert_eq!(
                compute_combined_weight_root(&base_root, bad),
                Err(ProofReceiptError::InvalidWeightBindingDigest {
                    field: "eym_sidecar_sha256"
                })
            );
        }
    }

    #[test]
    fn bind_certified_profile_and_record_certified_step_round_trip() {
        let base_root = sha256_hex(b"muse-glimmer-1.5-30b-nvfp4-weights");
        let sidecar = sha256_hex(b"muse-glimmer-1.5-eym-sidecar");
        let expected_combined =
            compute_combined_weight_root(&base_root, &sidecar).expect("valid digests must combine");

        let mut builder = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-nvfp4");
        builder
            .bind_certified_profile(&base_root, Some(&sidecar))
            .grammar_fsm_sha256(sha256_hex(b"json-schema::agent-call"))
            .speculative_draft_method("dflash");

        let d_exact = certify_greedy_argmax(10, 9.0, 2.0, 0.25);
        let d_refine = certify_greedy_argmax(20, 3.0, 2.9, 0.30);
        let d_uncert = certify_greedy_argmax(30, f32::NAN, 1.0, 0.10);
        // Decision certified token 40, but emitter emitted 41 -> must fail closed to Uncertifiable!
        let d_mismatch = certify_greedy_argmax(40, 12.0, 1.0, 0.05);

        builder
            .record_certified_step(
                10,
                GrammarAdmission::Admitted,
                d_exact,
                TokenProvenance::SpeculativeAccepted,
            )
            .record_certified_step(
                20,
                GrammarAdmission::Admitted,
                d_refine,
                TokenProvenance::TargetDirect,
            )
            .record_certified_step(
                30,
                GrammarAdmission::Admitted,
                d_uncert,
                TokenProvenance::TargetDirect,
            )
            .record_certified_step(
                41,
                GrammarAdmission::Admitted,
                d_mismatch,
                TokenProvenance::TargetDirect,
            );

        let receipt = builder.finish();
        assert_eq!(
            receipt.weight_merkle_root.as_deref(),
            Some(expected_combined.as_str())
        );
        assert_eq!(receipt.token_count, 4);
        assert!(receipt.all_tokens_grammar_admitted);
        assert_eq!(receipt.certified_bf16_exact_tokens, 1);
        assert_eq!(receipt.needs_refinement_tokens, 1);
        assert_eq!(receipt.uncertifiable_tokens, 2);
        assert_eq!(receipt.speculative_accepted_tokens, 1);
        assert!((receipt.max_logit_error_radius_upper - 0.30).abs() < 1e-12);
        assert_eq!(verify_inference_receipt(&receipt), Ok(()));

        // JSON round-trip preserves verification
        let json = serde_json::to_string(&receipt).expect("receipt must serialize");
        let parsed: InferenceProofReceipt =
            serde_json::from_str(&json).expect("receipt must deserialize");
        assert_eq!(parsed, receipt);
        assert_eq!(verify_inference_receipt(&parsed), Ok(()));

        // bind_certified_profile with None binds base root directly
        let mut base_only = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-nvfp4");
        base_only.bind_certified_profile(&base_root, None);
        let r_base = base_only.finish();
        assert_eq!(
            r_base.weight_merkle_root.as_deref(),
            Some(base_root.as_str())
        );
        assert_eq!(verify_inference_receipt(&r_base), Ok(()));

        // bind_certified_profile with invalid sidecar or invalid base fails closed to None
        let mut bad_sidecar = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-nvfp4");
        bad_sidecar.bind_certified_profile(&base_root, Some("not-a-valid-sha256"));
        let r_bad_sidecar = bad_sidecar.finish();
        assert_eq!(r_bad_sidecar.weight_merkle_root, None);
        assert_eq!(verify_inference_receipt(&r_bad_sidecar), Ok(()));

        let mut bad_base = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-nvfp4");
        bad_base.bind_certified_profile("UPPERCASE-INVALID", Some(&sidecar));
        let r_bad_base = bad_base.finish();
        assert_eq!(r_bad_base.weight_merkle_root, None);
        assert_eq!(verify_inference_receipt(&r_bad_base), Ok(()));
    }

    #[test]
    fn compute_progressive_weight_root_validates_domain_order_and_hex() {
        let plane0 = sha256_hex(b"muse-glimmer-1.5-plane0-nvfp4-4.5bpw");
        let plane1 = sha256_hex(b"muse-glimmer-1.5-plane1-tans-bf16-6.5bpw");

        let root_1 = compute_progressive_weight_root(&plane0, &plane1)
            .expect("valid plane0/plane1 digests must bind");
        let root_2 = compute_progressive_weight_root(&plane0, &plane1)
            .expect("binding must be deterministic");
        assert_eq!(root_1, root_2);
        assert_eq!(root_1.len(), 64);
        assert!(is_lower_hex_sha256(&root_1));

        // Exact specification match:
        // SHA-256("flux.progressive_bf16_binding.v1\0" || plane0 || "\0" || plane1)
        let mut expected_preimage = Vec::new();
        expected_preimage.extend_from_slice(b"flux.progressive_bf16_binding.v1\0");
        expected_preimage.extend_from_slice(plane0.as_bytes());
        expected_preimage.push(0);
        expected_preimage.extend_from_slice(plane1.as_bytes());
        assert_eq!(root_1, sha256_hex(&expected_preimage));

        // Domain-separated from compute_combined_weight_root and order-sensitive
        let eym_combined =
            compute_combined_weight_root(&plane0, &plane1).expect("valid digests combine");
        assert_ne!(root_1, eym_combined);
        let swapped =
            compute_progressive_weight_root(&plane1, &plane0).expect("swapped digests hash");
        assert_ne!(root_1, swapped);

        // Reject invalid hex digests on both fields
        let bad_digests = [
            "",
            "1234",
            &plane0.to_uppercase(),
            &format!("{plane0}a"),
            &plane0[..63],
            &format!("{}z", &plane0[..63]),
        ];
        for bad in bad_digests {
            assert_eq!(
                compute_progressive_weight_root(bad, &plane1),
                Err(ProofReceiptError::InvalidWeightBindingDigest {
                    field: "plane0_merkle_root"
                })
            );
            assert_eq!(
                compute_progressive_weight_root(&plane0, bad),
                Err(ProofReceiptError::InvalidWeightBindingDigest {
                    field: "plane1_merkle_root"
                })
            );
        }
    }

    #[test]
    fn record_progressive_step_streams_exact_and_fallback_outcomes_with_receipt_verification() {
        use spark_runtime::sampler::progressive_exact::EscalationReason;

        let plane0 = sha256_hex(b"plane0-weights");
        let plane1 = sha256_hex(b"plane1-residual");
        let progressive_root =
            compute_progressive_weight_root(&plane0, &plane1).expect("valid roots must bind");

        // 1. Mixed certified Plane-0 + escalated Plane-1 + unverified fallback
        let mut builder = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-anytime-bf16");
        builder
            .weight_merkle_root(progressive_root.clone())
            .grammar_fsm_sha256(sha256_hex(b"json-schema::progressive"))
            .speculative_draft_method("dflash");

        builder
            .record_progressive_step(
                GrammarAdmission::Admitted,
                ProgressiveStepOutcome::CertifiedPlane0Exact {
                    token_id: 101,
                    margin_lower: 3.5,
                    error_radius_upper: 0.35,
                },
                TokenProvenance::SpeculativeAccepted,
            )
            .record_progressive_step(
                GrammarAdmission::Admitted,
                ProgressiveStepOutcome::EscalatedToPlane1Exact {
                    plane0_token_id: Some(200),
                    exact_token_id: 202,
                    prevented_argmax_flip: true,
                    reason: EscalationReason::MarginBelowCertifiedThreshold,
                },
                TokenProvenance::TargetDirect,
            )
            .record_progressive_step(
                GrammarAdmission::Admitted,
                ProgressiveStepOutcome::UnverifiedPlane0Fallback { token_id: 303 },
                TokenProvenance::TargetDirect,
            );

        let receipt = builder.finish();
        assert_eq!(receipt.schema, INFERENCE_RECEIPT_SCHEMA_V1);
        assert_eq!(
            receipt.weight_merkle_root.as_deref(),
            Some(progressive_root.as_str())
        );
        assert_eq!(receipt.token_count, 3);
        assert!(receipt.all_tokens_grammar_admitted);
        assert_eq!(receipt.certified_bf16_exact_tokens, 2);
        assert_eq!(receipt.needs_refinement_tokens, 0);
        assert_eq!(receipt.uncertifiable_tokens, 1);
        assert_eq!(receipt.speculative_accepted_tokens, 1);
        assert!((receipt.max_logit_error_radius_upper - 0.35).abs() < 1e-12);
        assert_eq!(verify_inference_receipt(&receipt), Ok(()));

        // JSON round-trip preserves exact verification
        let json = serde_json::to_string(&receipt).expect("serialize progressive receipt");
        let parsed: InferenceProofReceipt =
            serde_json::from_str(&json).expect("deserialize progressive receipt");
        assert_eq!(parsed, receipt);
        assert_eq!(verify_inference_receipt(&parsed), Ok(()));

        // 2. Pure Plane-1 escalated step carries exact 0.0 error radius vs BF16
        let mut exact_only = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-anytime-bf16");
        exact_only
            .weight_merkle_root(progressive_root)
            .record_progressive_step(
                GrammarAdmission::Unconstrained,
                ProgressiveStepOutcome::EscalatedToPlane1Exact {
                    plane0_token_id: None,
                    exact_token_id: 77,
                    prevented_argmax_flip: false,
                    reason: EscalationReason::UncertifiablePlane0Logits,
                },
                TokenProvenance::TargetDirect,
            );
        let r_exact = exact_only.finish();
        assert_eq!(r_exact.token_count, 1);
        assert_eq!(r_exact.certified_bf16_exact_tokens, 1);
        assert_eq!(r_exact.needs_refinement_tokens, 0);
        assert_eq!(r_exact.uncertifiable_tokens, 0);
        assert_eq!(
            r_exact.max_logit_error_radius_upper.to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(verify_inference_receipt(&r_exact), Ok(()));

        // 3. Manually constructed CertifiedPlane0Exact with NaN error radius fails closed to Uncertifiable
        let mut nan_builder = ProofReceiptBuilder::new("m");
        nan_builder.record_progressive_step(
            GrammarAdmission::Unconstrained,
            ProgressiveStepOutcome::CertifiedPlane0Exact {
                token_id: 9,
                margin_lower: 4.0,
                error_radius_upper: f64::NAN,
            },
            TokenProvenance::TargetDirect,
        );
        let r_nan = nan_builder.finish();
        assert_eq!(r_nan.certified_bf16_exact_tokens, 0);
        assert_eq!(r_nan.uncertifiable_tokens, 1);
        assert_eq!(verify_inference_receipt(&r_nan), Ok(()));
    }

    #[test]
    fn progressive_controller_end_to_end_streams_100_percent_certified_receipt() {
        use spark_runtime::sampler::margin_cert::{CertifiedMarginProfile, LogitSoftcapEnvelope};
        use spark_runtime::sampler::progressive_exact::{
            Plane1ExactOracle, ProgressiveExactnessConfig, ProgressiveExactnessController,
        };

        struct FixedStepOracle(Vec<Vec<f32>>);

        impl Plane1ExactOracle for FixedStepOracle {
            type Error = &'static str;

            fn recompute_exact_bf16_logits(
                &mut self,
                step_idx: usize,
            ) -> Result<Vec<f32>, Self::Error> {
                self.0.get(step_idx).cloned().ok_or("out of range")
            }
        }

        let profile =
            CertifiedMarginProfile::new(1.0, Some(LogitSoftcapEnvelope::muse_glimmer_1_5()))
                .expect("valid Muse Glimmer profile");
        let cfg = ProgressiveExactnessConfig::new(profile, 4.5, 6.5);
        let mut controller =
            ProgressiveExactnessController::new(cfg).expect("progressive config must validate");
        let mut oracle = FixedStepOracle(vec![
            vec![10.0, 1.0, 0.5],  // unused: Plane-0 certifies directly
            vec![1.0, 2.4, 2.1],   // escalated: Plane-1 saves argmax flip (2 -> 1)
            vec![0.0, -1.0, 12.0], // unused: Plane-0 certifies directly
        ]);

        let plane0_steps: [&[f32]; 3] = [&[9.8, 1.1, 0.6], &[1.0, 2.1, 2.2], &[0.1, -0.9, 11.8]];

        let plane0_root = sha256_hex(b"muse-glimmer-plane0-root");
        let plane1_root = sha256_hex(b"muse-glimmer-plane1-root");
        let combined_root = compute_progressive_weight_root(&plane0_root, &plane1_root)
            .expect("valid merkle roots must combine");

        let mut builder = ProofReceiptBuilder::new("muse-glimmer-1.5-30b-progressive");
        builder
            .weight_merkle_root(combined_root)
            .grammar_fsm_sha256(sha256_hex(b"json-schema::e2e"));

        for (step_idx, logits) in plane0_steps.iter().enumerate() {
            let outcome = controller
                .decide_step(step_idx, logits, &mut oracle)
                .expect("progressive step must succeed");
            builder.record_progressive_step(
                GrammarAdmission::Admitted,
                outcome,
                TokenProvenance::TargetDirect,
            );
        }

        let receipt = builder.finish();
        assert_eq!(receipt.token_count, 3);
        assert_eq!(receipt.certified_bf16_exact_tokens, 3);
        assert_eq!(receipt.needs_refinement_tokens, 0);
        assert_eq!(receipt.uncertifiable_tokens, 0);
        assert!(receipt.all_tokens_grammar_admitted);
        assert_eq!(controller.telemetry().plane0_certified_exact_tokens, 2);
        assert_eq!(controller.telemetry().plane1_escalated_tokens, 1);
        assert_eq!(controller.telemetry().argmax_flips_prevented, 1);
        assert!(controller.telemetry().exact_bf16_equivalence_guaranteed());
        assert_eq!(verify_inference_receipt(&receipt), Ok(()));
    }
}
