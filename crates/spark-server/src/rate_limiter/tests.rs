// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn cfg(rpm: u64, tpm: u64) -> RateLimitConfig {
    RateLimitConfig {
        rpm,
        tpm,
        burst_rpm: rpm,
        burst_tpm: tpm,
    }
}

#[test]
fn disabled_limiter_always_allows() {
    let lim = RateLimiter::with_config(cfg(0, 0));
    for _ in 0..100 {
        let d = lim.admit("k", 10_000);
        assert!(d.allowed);
    }
}

#[test]
fn request_bucket_blocks_after_burst() {
    let lim = RateLimiter::with_config(cfg(2, 0));
    assert!(lim.admit("k", 0).allowed);
    assert!(lim.admit("k", 0).allowed);
    let d = lim.admit("k", 0);
    assert!(!d.allowed);
    assert!(matches!(d.denied_by, Some(DenialReason::Requests)));
    assert!(d.retry_after_secs >= 1);
}

#[test]
fn token_bucket_blocks_on_oversized_request() {
    let lim = RateLimiter::with_config(cfg(0, 1000));
    assert!(lim.admit("k", 600).allowed);
    // 600 consumed, 400 left; next 500 should deny.
    let d = lim.admit("k", 500);
    assert!(!d.allowed);
    assert!(matches!(d.denied_by, Some(DenialReason::Tokens)));
}

#[test]
fn keys_do_not_interfere() {
    let lim = RateLimiter::with_config(cfg(1, 0));
    assert!(lim.admit("a", 0).allowed);
    assert!(lim.admit("b", 0).allowed);
    assert!(!lim.admit("a", 0).allowed);
    assert!(!lim.admit("b", 0).allowed);
}

#[test]
fn identity_prefers_bearer_and_x_api_key_case_insensitively() {
    use axum::http::{HeaderMap, HeaderValue, header};
    let mut h = HeaderMap::new();
    h.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("bearer sk-abc"),
    );
    h.insert("x-forwarded-for", HeaderValue::from_static("1.2.3.4"));
    let id_lower = extract_identity_with_proxy(&h, None, true);
    assert!(id_lower.starts_with("bearer:"), "{id_lower}");

    let mut h_upper = HeaderMap::new();
    h_upper.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-abc"),
    );
    assert_eq!(id_lower, extract_identity(&h_upper, None));

    let mut h_x = HeaderMap::new();
    h_x.insert("x-api-key", HeaderValue::from_static("sk-abc"));
    assert_eq!(extract_identity(&h_x, None), id_lower);
}

#[test]
fn identity_ignores_xff_unless_trust_proxy_enabled() {
    use axum::http::{HeaderMap, HeaderValue};
    let mut h = HeaderMap::new();
    h.insert(
        "x-forwarded-for",
        HeaderValue::from_static("9.9.9.9, 1.1.1.1"),
    );
    let peer: std::net::SocketAddr = "127.0.0.1:9000".parse().unwrap();
    // Default (untrusted proxy): ignores spoofable X-Forwarded-For and uses peer IP.
    assert_eq!(extract_identity(&h, Some(peer)), "peer:127.0.0.1");
    assert_eq!(extract_identity(&h, None), "peer:unknown");
    // Explicit trusted proxy opt-in: honors first X-Forwarded-For entry.
    assert_eq!(
        extract_identity_with_proxy(&h, Some(peer), true),
        "xff:9.9.9.9"
    );
    let empty = HeaderMap::new();
    assert_eq!(
        extract_identity_with_proxy(&empty, Some(peer), true),
        "peer:127.0.0.1"
    );
}

#[test]
fn token_refund_restores_budget() {
    let lim = RateLimiter::with_config(cfg(0, 1000));
    assert!(lim.admit("k", 900).allowed);
    lim.refund_tokens("k", 500);
    assert!(lim.admit("k", 500).allowed);
}

#[test]
fn max_keys_cap_fails_closed_without_unbounded_map_growth() {
    let lim = RateLimiter::with_config_and_max_keys(cfg(1, 1000), 3);
    assert!(lim.admit("k0", 100).allowed);
    assert!(lim.admit("k1", 100).allowed);
    assert!(lim.admit("k2", 100).allowed);
    assert_eq!(lim.key_count(), 3);

    // Beyond MAX_KEYS with all entries active: fail closed without inserting.
    for i in 3..10 {
        let d = lim.admit(&format!("k{i}"), 100);
        assert!(!d.allowed, "overflow key k{i} must fail closed");
        assert!(matches!(d.denied_by, Some(DenialReason::Requests)));
        assert!(d.retry_after_secs > 0);
        assert_eq!(lim.key_count(), 3, "key map must stay strictly bounded");
    }

    // Existing tracked keys still enforce their bucket limits.
    let existing = lim.admit("k0", 100);
    assert!(!existing.allowed);
    assert!(matches!(existing.denied_by, Some(DenialReason::Requests)));
    assert_eq!(lim.key_count(), 3);
}

#[test]
fn request_context_mark_settled_is_once_and_shared_across_clones() {
    let ctx = RequestContext::new("peer:127.0.0.1".to_string(), 4096);
    let cloned = ctx.clone();
    assert!(ctx.mark_settled(), "first settlement must succeed");
    assert!(
        !cloned.mark_settled(),
        "cloned context must observe settlement to prevent double-refund"
    );
    assert!(!ctx.mark_settled());
}

#[test]
fn tpm_below_max_seq_len_clamps_upfront_reservation_instead_of_permanent_429() {
    // Regression for P1-3: realistic TPM budget (60k) below model max_seq_len (131k).
    let lim = RateLimiter::with_config(cfg(0, 60_000));
    let decision = lim.admit("tenant-a", 131_072);
    assert!(
        decision.allowed,
        "0 < burst_tpm < max_seq_len must admit via clamped reservation"
    );
    assert_eq!(decision.reserved_tokens, 60_000);
    assert_eq!(decision.requests, BucketSnapshot::disabled());
    assert_eq!(decision.tokens.limit, Some(60_000));
    assert_eq!(decision.tokens.remaining, Some(0));

    // Settling a 100-token request refunds 59,900 tokens.
    let ctx = RequestContext::new("tenant-a".to_string(), decision.reserved_tokens);
    assert!(lim.settle_request(&ctx, 100));
    assert!(
        !lim.settle_request(&ctx, 100),
        "second settlement must be idempotent no-op"
    );
    assert!(
        lim.admit("tenant-a", 50_000).allowed,
        "refunded budget must be reusable"
    );
}

#[test]
fn disabled_dimension_emits_none_snapshots_never_limit_one() {
    // Regression for P2-8: rpm > 0, tpm == 0 must leave tokens snapshot disabled.
    let rpm_only = RateLimiter::with_config(cfg(60, 0));
    let d = rpm_only.admit("k", 131_072);
    assert!(d.allowed);
    assert_eq!(d.reserved_tokens, 0);
    assert_eq!(d.requests.limit, Some(60));
    assert_eq!(d.requests.remaining, Some(59));
    assert_eq!(d.tokens, BucketSnapshot::disabled());

    // Conversely, tpm > 0, rpm == 0 must leave requests snapshot disabled.
    let tpm_only = RateLimiter::with_config(cfg(0, 10_000));
    let d2 = tpm_only.admit("k", 1_000);
    assert!(d2.allowed);
    assert_eq!(d2.reserved_tokens, 1_000);
    assert_eq!(d2.requests, BucketSnapshot::disabled());
    assert_eq!(d2.tokens.limit, Some(10_000));
    assert_eq!(d2.tokens.remaining, Some(9_000));
}

#[test]
fn debit_overage_and_settle_reconcile_multi_choice_excess_tokens() {
    // Regression for P2-6: blocking n > 1 consuming far more than reserved tokens.
    let lim = RateLimiter::with_config(cfg(0, 60_000));
    let d = lim.admit("k", 32_768);
    assert!(d.allowed);
    assert_eq!(d.reserved_tokens, 32_768);

    // Request with n=4 consumes 120,000 actual tokens (> 32,768 reserved -> 87,232 overage).
    let ctx = RequestContext::new("k".to_string(), d.reserved_tokens);
    assert!(lim.settle_request(&ctx, 120_000));

    // Bucket is now in negative debt (~-60,000), so even a tiny follow-up is denied
    // with remaining=0 (never negative) and a positive retry_after_secs.
    let next = lim.admit("k", 10);
    assert!(!next.allowed, "overage debt must block subsequent burst");
    assert!(matches!(next.denied_by, Some(DenialReason::Tokens)));
    assert_eq!(next.tokens.remaining, Some(0));
    assert!(next.retry_after_secs >= 1);
}
