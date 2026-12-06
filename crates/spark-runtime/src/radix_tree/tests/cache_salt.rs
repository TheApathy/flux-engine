// SPDX-License-Identifier: AGPL-3.0-only

//! RigMark / OpenAI `cache_salt` isolation tests for `RadixTree` and `SsmSnapshotIndex`.

use crate::prefix_cache::{
    PrefixCache, PrefixProbeMode, ScopedCacheSalt, current_cache_salt, hash_cache_salt,
    with_cache_salt,
};
use crate::radix_tree::RadixTree;

#[test]
fn test_hash_cache_salt_contract_and_raii_nesting() {
    assert_eq!(hash_cache_salt(None), 0);
    assert_eq!(hash_cache_salt(Some("")), 0);
    let salt_a = hash_cache_salt(Some("rigmark-salt-A"));
    let salt_b = hash_cache_salt(Some("rigmark-salt-B"));
    assert_ne!(salt_a, 0);
    assert_ne!(salt_b, 0);
    assert_ne!(salt_a, salt_b);
    assert_eq!(salt_a, hash_cache_salt(Some("rigmark-salt-A")));

    assert_eq!(current_cache_salt(), 0);
    {
        let _g1 = ScopedCacheSalt::enter(salt_a);
        assert_eq!(current_cache_salt(), salt_a);
        with_cache_salt(salt_b, || {
            assert_eq!(current_cache_salt(), salt_b);
        });
        assert_eq!(current_cache_salt(), salt_a);
    }
    assert_eq!(current_cache_salt(), 0);
}

#[test]
fn test_cache_salt_isolates_identical_tokens_and_preserves_warm_hits() {
    let tree = RadixTree::new();
    let bs = 16usize;
    let tokens: Vec<u32> = (0..64u32).collect();
    let salt_a = hash_cache_salt(Some("salt-A"));
    let salt_b = hash_cache_salt(Some("salt-B"));

    // 1. Unsalted request populates physical blocks [10..=13] + snapshot 1.
    let unsalted_blocks = [10u32, 11, 12, 13];
    let (disp, _) = tree.insert_with_snapshot(&tokens, &unsalted_blocks, &[], bs, 1, 0xAA, 0);
    assert!(disp.is_none());
    tree.release(&tokens, bs);

    // 2. Cold request with `salt-A` on IDENTICAL tokens MUST miss completely.
    with_cache_salt(salt_a, || {
        assert!(tree.lookup(&tokens, bs, 0xAA).is_empty());
        assert!(tree.lookup_paired(&tokens, bs, 0xAA).is_empty());
        assert_eq!(
            tree.peek_matched_tokens(&tokens, bs, 0xAA, PrefixProbeMode::Attention),
            0
        );
        assert_eq!(
            tree.peek_matched_tokens(&tokens, bs, 0xAA, PrefixProbeMode::PairedHybrid),
            0
        );

        let salt_a_blocks = [20u32, 21, 22, 23];
        let (disp, _) = tree.insert_with_snapshot(&tokens, &salt_a_blocks, &[], bs, 2, 0xBB, 0);
        assert!(disp.is_none());
        tree.release(&tokens, bs);
    });

    // 3. Warm request with `salt-A` MUST hit `salt-A`'s blocks & snapshot (never unsalted).
    with_cache_salt(salt_a, || {
        let hit = tree.lookup_paired(&tokens, bs, 0xBB);
        assert_eq!(hit.matched_tokens, 64);
        assert_eq!(hit.matched_blocks, [20, 21, 22, 23]);
        assert_eq!(hit.ssm_snapshot, Some(2));
        assert_eq!(hit.ssm_snapshot_tokens, 64);
        tree.release_matched(&tokens, bs, hit.matched_tokens);
    });

    // 4. Cold request with `salt-B` on IDENTICAL tokens MUST miss both unsalted and `salt-A`.
    with_cache_salt(salt_b, || {
        assert!(tree.lookup(&tokens, bs, 0xBB).is_empty());
        assert!(tree.lookup_paired(&tokens, bs, 0xBB).is_empty());

        let salt_b_blocks = [30u32, 31, 32, 33];
        let (disp, _) = tree.insert_with_snapshot(&tokens, &salt_b_blocks, &[], bs, 3, 0xCC, 0);
        assert!(disp.is_none());
        tree.release(&tokens, bs);
    });

    // 5. Unsalted, `salt-A`, and `salt-B` all coexist without overwriting one another!
    let unsalted_hit = tree.lookup_paired(&tokens, bs, 0xAA);
    assert_eq!(unsalted_hit.matched_blocks, [10, 11, 12, 13]);
    assert_eq!(unsalted_hit.ssm_snapshot, Some(1));
    tree.release_matched(&tokens, bs, unsalted_hit.matched_tokens);

    with_cache_salt(salt_a, || {
        let hit_a = tree.lookup_paired(&tokens, bs, 0xBB);
        assert_eq!(hit_a.matched_blocks, [20, 21, 22, 23]);
        assert_eq!(hit_a.ssm_snapshot, Some(2));
        tree.release_matched(&tokens, bs, hit_a.matched_tokens);
    });

    with_cache_salt(salt_b, || {
        let hit_b = tree.lookup_paired(&tokens, bs, 0xCC);
        assert_eq!(hit_b.matched_blocks, [30, 31, 32, 33]);
        assert_eq!(hit_b.ssm_snapshot, Some(3));
        tree.release_matched(&tokens, bs, hit_b.matched_tokens);
    });

    assert_eq!(tree.salt_root_count(), 2);
    assert_eq!(tree.stats(), (12, 12));

    // 6. Evicting all 12 blocks reclaims both sentinel salt roots onto `free_nodes` (zero leak).
    let evicted = tree.evict(12);
    assert_eq!(evicted.physical.len(), 12);
    assert_eq!(tree.salt_root_count(), 0);
    assert_eq!(tree.stats(), (0, 0));
}
