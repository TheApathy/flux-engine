// SPDX-License-Identifier: AGPL-3.0-only

use super::test_gpu::MemoryGpu;
use super::tests::{encode, geometry, image};
use super::*;

#[test]
fn a_forced_hash_collision_does_not_reuse_different_pixel_bits() {
    let gpu = MemoryGpu::new();
    let scratch = gpu.alloc(128).unwrap();
    let destination = gpu.alloc(4).unwrap();
    let mut state = VisionEmbeddingState::new(128, 1);
    let original = [image(3.0, 2, 2)];
    let changed = [image(9.0, 2, 2)];
    state
        .prepare(&gpu, &original, geometry(), true, 0, 7, |p, h, w| {
            encode(&gpu, scratch, p, h, w)
        })
        .unwrap();
    let collision = layout::cache_key(&changed, geometry(), 0);
    state
        .published
        .as_mut()
        .unwrap()
        .1
        .as_mut()
        .unwrap()
        .fingerprint = collision;
    assert!(
        !state
            .prepare(&gpu, &changed, geometry(), true, 0, 7, |p, h, w| encode(
                &gpu, scratch, p, h, w
            ))
            .unwrap()
    );
    state
        .splice(&gpu, &[99], 99, 0, 1, destination, 2, 2, 7)
        .unwrap();
    assert_eq!(gpu.bytes(destination), vec![9; 4]);
    state.release(&gpu).unwrap();
}

#[test]
fn exact_cache_confirmation_is_bounded_and_preserves_negative_zero() {
    let original = [image(0.0, 2, 2)];
    assert!(cache::ExactCacheKey::capture(&original, 0, 1, 4).is_none());
    let exact = cache::ExactCacheKey::capture(&original, 0, 1, 32 * 1024).unwrap();
    let mut changed = original.clone();
    changed[0].0[1] = -0.0;
    assert!(!exact.matches(&changed, 0, 1));
    assert!(!exact.matches(&original, 1, 1));
    assert!(exact.matches(&original, 0, 1));
}

#[test]
fn encoder_offset_alias_and_overflow_fail_before_copy_without_publishing() {
    let gpu = MemoryGpu::new();
    let scratch = gpu.alloc(128).unwrap();
    let mut state = VisionEmbeddingState::new(128, 1);
    let images = [image(3.0, 2, 4)];
    state
        .prepare(&gpu, &images, geometry(), false, 0, 7, |p, h, w| {
            encode(&gpu, scratch, p, h, w)
        })
        .unwrap();
    let aggregate = state.buffer;
    let intact = gpu.bytes(aggregate);
    let copies = gpu.copy_count();
    for bad_source in [
        aggregate.offset(2),
        DevicePtr(aggregate.0 - 2),
        DevicePtr(u64::MAX - 1),
    ] {
        assert!(
            state
                .prepare(&gpu, &images, geometry(), false, 0, 7, |_, _, _| Ok((
                    bad_source, 4
                )))
                .is_err()
        );
        assert!(!state.is_ready());
        assert_eq!(gpu.copy_count(), copies);
        assert_eq!(gpu.bytes(aggregate), intact);
    }
    state.release(&gpu).unwrap();
}

#[test]
fn published_fingerprint_tracks_content_even_with_vit_cache_disabled() {
    let gpu = MemoryGpu::new();
    let scratch = gpu.alloc(128).unwrap();
    let mut state = VisionEmbeddingState::new(128, 1);
    let img_a = [image(3.0, 2, 2)];
    let img_b = [image(7.0, 2, 2)];

    assert_eq!(state.published_fingerprint(), None);

    // ViT cache disabled (`cache = false`) still publishes a deterministic content fingerprint.
    state
        .prepare(&gpu, &img_a, geometry(), false, 0, 7, |p, h, w| {
            encode(&gpu, scratch, p, h, w)
        })
        .unwrap();
    let fp_a_uncached = state.published_fingerprint().unwrap();

    // ViT cache enabled (`cache = true`) produces the identical fingerprint for the same image.
    state
        .prepare(&gpu, &img_a, geometry(), true, 0, 7, |p, h, w| {
            encode(&gpu, scratch, p, h, w)
        })
        .unwrap();
    let fp_a_cached = state.published_fingerprint().unwrap();
    assert_eq!(fp_a_uncached, fp_a_cached);

    // Distinct image content yields a distinct fingerprint.
    state
        .prepare(&gpu, &img_b, geometry(), true, 0, 7, |p, h, w| {
            encode(&gpu, scratch, p, h, w)
        })
        .unwrap();
    let fp_b = state.published_fingerprint().unwrap();
    assert_ne!(fp_a_cached, fp_b);

    // Empty prepare clears published fingerprint.
    state
        .prepare(&gpu, &[], geometry(), true, 0, 7, |_, _, _| unreachable!())
        .unwrap();
    assert_eq!(state.published_fingerprint(), None);
    state.release(&gpu).unwrap();
}

#[test]
fn vision_cache_salt_isolates_distinct_images_and_enables_same_image_prefix_reuse() {
    use spark_runtime::prefix_cache::{NonCausalSpan, PrefixCache, ScopedCacheSalt};
    use spark_runtime::radix_tree::RadixTree;

    let fp_a = layout::cache_key(&[image(3.0, 2, 4)], geometry(), 3);
    let fp_b = layout::cache_key(&[image(9.0, 2, 4)], geometry(), 3);
    let salt_a = mix_vision_cache_salt(0, fp_a);
    let salt_b = mix_vision_cache_salt(0, fp_b);
    let salt_a_tenant2 = mix_vision_cache_salt(42, fp_a);

    assert_ne!(salt_a, 0);
    assert_ne!(salt_b, 0);
    assert_ne!(salt_a, salt_b);
    assert_ne!(salt_a, salt_a_tenant2);

    // 48-token prompt (block_size=16 -> 3 blocks), image pad span at [16..32), text suffix [32..48).
    let mut prompt_turn1: Vec<u32> = (1000..1048).collect();
    for tok in &mut prompt_turn1[16..32] {
        *tok = 999_999; // <|image_pad|>
    }
    let mut prompt_turn2 = prompt_turn1.clone();
    prompt_turn2.extend(2000..2016); // +16 new text tokens on turn 2
    let spans = [NonCausalSpan::new(16, 32)];
    let tree = RadixTree::new();
    let session = 0xCAFE_BABEu64;

    // Turn 1 with Image A inserts KV blocks + Marconi snapshot under salt_a.
    {
        let _g = ScopedCacheSalt::enter(salt_a);
        let (displaced, _) = tree.insert_with_snapshot_and_noncausal_spans(
            &prompt_turn1,
            &[10, 11, 12],
            &[],
            16,
            5,
            session,
            0,
            &spans,
        );
        assert_eq!(displaced, None);
        tree.release(&prompt_turn1, 16);
    }

    // Turn 2 with the SAME Image A hits all 48 tokens + Marconi snapshot 5.
    {
        let _g = ScopedCacheSalt::enter(salt_a);
        let hit = tree.lookup_paired(&prompt_turn2, 16, session);
        assert_eq!(hit.matched_tokens, 48);
        assert_eq!(hit.matched_blocks, vec![10, 11, 12]);
        assert_eq!(hit.ssm_snapshot, Some(5));
        assert_eq!(hit.ssm_snapshot_tokens, 48);
        tree.release_matched(&prompt_turn2, 16, hit.matched_tokens);
    }

    // Turn 2 with a DIFFERENT Image B (identical token IDs!) MUST miss completely.
    {
        let _g = ScopedCacheSalt::enter(salt_b);
        let miss = tree.lookup_paired(&prompt_turn2, 16, session);
        assert!(miss.is_empty());
        assert_eq!(miss.ssm_snapshot, None);
    }

    // Unsalted text-only lookup (salt = 0) with identical token IDs MUST miss completely.
    {
        let _g = ScopedCacheSalt::enter(0);
        let miss = tree.lookup_paired(&prompt_turn2, 16, session);
        assert!(miss.is_empty());
        assert_eq!(miss.ssm_snapshot, None);
    }
}
