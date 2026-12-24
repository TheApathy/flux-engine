# SPDX-License-Identifier: AGPL-3.0-only
"""The top-level recipes/ mirror must match repro-kit/recipes/ byte for byte.

The image, launcher (flux-autodetect), suite, gates and their tests read
repro-kit/recipes/. The host-side scripts/flux_env_bridge.sh and the operator
docs read recipes/. A recipe edited in one tree only (9.15.3.1 shipped
MTP_CONF=0.6 in repro-kit/recipes/ while recipes/ kept 0) gives host and
container different policies under the same mode name.
"""

from pathlib import Path
import re
import tomllib
import unittest

NATIVE_QWEN4_MAX_CONTEXT = 262_144

KIT = Path(__file__).resolve().parents[1]
CANONICAL = KIT / "recipes"
MIRROR = KIT.parent / "recipes"
# Each tree keeps its own index page; only operating files are mirrored.
MIRRORED_SUFFIXES = (".env", ".argv", ".toml")

# Overlay / hardware-topology .env fragments are never loaded standalone:
# `flux-autodetect` layers each of them on top of `flux-nextgen-max-prefill-decode.env`
# (see build_launch_plan cluster modes and _apply_hw_overlay). Every overlay is
# validated layered on its base recipe below (never silently skipped).
OVERLAY_ENV_BASES = {
    "2x-spark-cluster.env": "flux-nextgen-max-prefill-decode.env",
    "2x-spark-tp2-disagg.env": "flux-nextgen-max-prefill-decode.env",
    "3x-spark-pp3-disagg.env": "flux-nextgen-max-prefill-decode.env",
    "4x-spark-cluster.env": "flux-nextgen-max-prefill-decode.env",
    "6x-spark-cluster.env": "flux-nextgen-max-prefill-decode.env",
    "8x-spark-cluster.env": "flux-nextgen-max-prefill-decode.env",
    "nvidia-blackwell-sm120.env": "flux-nextgen-max-prefill-decode.env",
    "nvidia-hopper-sm90.env": "flux-nextgen-max-prefill-decode.env",
}

# Explicit allow-list for recipes that intentionally keep ATLAS_QWEN4_PREFILL_NATIVE=1
# (or TOML [precision] prefill_dense="native") together with
# ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1 (so hyper-connection prefill stays in 4-bit).
# Every entry must name its concrete reason and must match an existing recipe.
PREFILL_NATIVE_HC_FUSED_PREP_ALLOWLIST = {
    "qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local.yaml": (
        "v1.3.7/v1.3.8 keeps Flash-Next QAD5500 HC prefill in 4-bit to match measured runs; "
        "PREP=0 is tracked for a future release"
    ),
    "repro-kit/recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env": (
        "v1.3.7/v1.3.8 keeps Flash-Next QAD5500 HC prefill in 4-bit to match measured runs; "
        "PREP=0 is tracked for a future release"
    ),
    "recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env": (
        "v1.3.7/v1.3.8 keeps Flash-Next QAD5500 HC prefill in 4-bit to match measured runs; "
        "PREP=0 is tracked for a future release"
    ),
    "repro-kit/recipes/qwen38-flash-next-native-dense.toml": (
        "v1.3.7/v1.3.8 leaves schema-1 native-dense.toml unchanged; HC_FUSED_PREP=0 is tracked for a future release"
    ),
    "recipes/qwen38-flash-next-native-dense.toml": (
        "v1.3.7/v1.3.8 leaves schema-1 native-dense.toml unchanged; HC_FUSED_PREP=0 is tracked for a future release"
    ),
}


def operating_files(root):
    return {path.name for path in root.iterdir() if path.is_file() and path.suffix in MIRRORED_SUFFIXES}


def parse_env_file(path):
    env_map = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].strip()
        if "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        env_map[k.strip()] = v.strip().strip('"').strip("'")
    return env_map


def parse_yaml_atlas_env(path):
    env_map = {}
    in_env = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "env:":
            in_env = True
            continue
        if in_env:
            if not line.startswith("    "):
                break
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            k, v = stripped.split(":", 1)
            env_map[k.strip()] = v.strip().strip('"').strip("'")
    return env_map


def parse_yaml_max_model_len(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s+max_model_len:\s*(\d+)\s*(?:#.*)?$", line)
        if m:
            return int(m.group(1))
    return None


def parse_env_max_context(path):
    max_ctx = None
    for line in path.read_text(encoding="utf-8").splitlines():
        for m in re.finditer(
            r"(?:--max-seq-len|--max-model-len|FLUX_MAX_MODEL_LEN|MAX_SEQ_LEN)\s*[=\s]\s*(\d+)",
            line,
        ):
            val = int(m.group(1))
            max_ctx = val if max_ctx is None else max(max_ctx, val)
    return max_ctx


def parse_toml_recipe_env(path):
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    env_map = {}
    for section_name in ("numerics_env", "route_env", "env"):
        sec = doc.get(section_name)
        if isinstance(sec, dict):
            for k, v in sec.items():
                env_map[str(k)] = str(v)
    precision = doc.get("precision")
    if isinstance(precision, dict) and str(precision.get("prefill_dense", "")).strip().lower() == "native":
        env_map.setdefault("ATLAS_QWEN4_PREFILL_NATIVE", "1")
    return env_map


def assert_qwen4_yarn_core16_prereqs(test_case, label, env_map, max_context):
    if max_context is None or max_context <= NATIVE_QWEN4_MAX_CONTEXT:
        return
    if env_map.get("ATLAS_QWEN4_PREFILL_ATTN_CORE16") != "1":
        return
    fast_proj = env_map.get("ATLAS_QWEN4_PREFILL_FAST_PROJ", "")
    fast_proj_tokens = {tok.strip().lower() for tok in fast_proj.split(",") if tok.strip()}
    test_case.assertTrue(
        bool(fast_proj_tokens & {"all", "attn"}),
        f"{label}: CORE16=1 with context {max_context} > {NATIVE_QWEN4_MAX_CONTEXT} (YaRN) "
        f"requires ATLAS_QWEN4_PREFILL_FAST_PROJ=all|attn (got {fast_proj!r})",
    )
    test_case.assertIn(
        env_map.get("ATLAS_QWEN4_PREFILL_ATTN_FLASH"),
        ("1", "2"),
        f"{label}: CORE16=1 with context {max_context} > {NATIVE_QWEN4_MAX_CONTEXT} (YaRN) "
        f"requires ATLAS_QWEN4_PREFILL_ATTN_FLASH=1|2",
    )
    for req in (
        "ATLAS_QWEN4_PREFILL_ATTN_FULLROW",
        "ATLAS_QWEN4_PREFILL_ATTN_DEVICE16",
        "ATLAS_QWEN4_PREFILL_ATTN_PREP_FUSED",
    ):
        test_case.assertEqual(
            env_map.get(req),
            "1",
            f"{label}: CORE16=1 with context {max_context} > {NATIVE_QWEN4_MAX_CONTEXT} (YaRN) "
            f"requires {req}=1 (prefill_moe_admit.rs)",
        )


def assert_qwen4_prefill_preconditions(test_case, label, env_map):
    if env_map.get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_T") == "1":
        if env_map.get("ATLAS_QWEN4_PREFILL_MOE_STREAM") != "1":
            test_case.assertEqual(
                env_map.get("ATLAS_UNIFIED_MOE_LAYOUT"),
                "1",
                f"{label}: ATLAS_QWEN4_PREFILL_MOE_COMPACT_T=1 requires ATLAS_UNIFIED_MOE_LAYOUT=1",
            )
        for req in ("ATLAS_QWEN4_PREFILL_MOE_COMPACT", "ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32"):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_PREFILL_MOE_COMPACT_T=1 requires {req}=1",
            )
    slot_mxfp8 = env_map.get("ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8")
    if slot_mxfp8 in ("1", "2"):
        for req in (
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT",
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT_T",
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32",
            "ATLAS_QWEN4_PREFILL_MOE_W4A8",
        ):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8={slot_mxfp8} requires {req}=1",
            )
        compact_v2 = env_map.get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2", "0")
        test_case.assertTrue(
            compact_v2.isdigit() and int(compact_v2) > 0,
            f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8={slot_mxfp8} requires COMPACT_V2>0 (got {compact_v2!r})",
        )
        test_case.assertIn(
            env_map.get("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE"),
            ("2", "7"),
            f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8={slot_mxfp8} requires W4A8_WIDE=2|7",
        )
    if env_map.get("ATLAS_QWEN4_PREFILL_MOE_SLOT_BF16_FUSED") == "1":
        for req in (
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT",
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT_T",
            "ATLAS_QWEN4_PREFILL_MOE_COMPACT_K32",
            "ATLAS_QWEN4_PREFILL_MOE_W4A8",
        ):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_BF16_FUSED=1 requires {req}=1",
            )
        compact_v2 = env_map.get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_V2", "0")
        test_case.assertTrue(
            compact_v2.isdigit() and int(compact_v2) > 0,
            f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_BF16_FUSED=1 requires COMPACT_V2>0 (got {compact_v2!r})",
        )
        test_case.assertIn(
            env_map.get("ATLAS_QWEN4_PREFILL_MOE_W4A8_WIDE"),
            ("2", "7"),
            f"{label}: ATLAS_QWEN4_PREFILL_MOE_SLOT_BF16_FUSED=1 requires W4A8_WIDE=2|7",
        )
    if env_map.get("ATLAS_QWEN4_PREFILL_WIDE", "0") not in ("", "0"):
        for req in (
            "ATLAS_QWEN4_PREFILL_MULTI_CHUNK",
            "ATLAS_QWEN4_K16_EXACT",
            "ATLAS_QWEN4_PREFILL_HC_EXACT",
            "ATLAS_QWEN4_PREFILL_SSM_EXACT",
            "ATLAS_QWEN4_PREFILL_ATTN_CORE16",
            "ATLAS_QWEN4_PREFILL_ATTN_QKV16",
            "ATLAS_QWEN4_PREFILL_ATTN_O16",
        ):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_PREFILL_WIDE requires {req}=1",
            )
    if env_map.get("ATLAS_QWEN4_PREFILL_QSA_FP8", "") not in ("", "0", "off"):
        test_case.assertEqual(
            env_map.get("ATLAS_QWEN4_PREFILL_QSA_V2"),
            "1",
            f"{label}: ATLAS_QWEN4_PREFILL_QSA_FP8 requires ATLAS_QWEN4_PREFILL_QSA_V2=1",
        )
    if env_map.get("ATLAS_QWEN4_BATCHED_K5") == "1":
        for req in ("ATLAS_QWEN4_VERIFY_OPROJ_ROWS", "ATLAS_MOE_T_LANES"):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_BATCHED_K5=1 requires {req}=1",
            )
    if env_map.get("ATLAS_QWEN4_PREFILL_MHC_GATEPRE") == "1":
        test_case.assertIn(
            slot_mxfp8,
            ("1", "2"),
            f"{label}: ATLAS_QWEN4_PREFILL_MHC_GATEPRE=1 requires ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8=1",
        )
    if (
        env_map.get("ATLAS_QWEN4_K5_HYBRID") == "1"
        and env_map.get("ATLAS_QWEN4_HYBRID_ALL_K") == "1"
    ):
        for req in ("ATLAS_QWEN4_K5_BATCH_SSM", "ATLAS_QWEN4_K5_BATCH_GDN"):
            test_case.assertEqual(
                env_map.get(req),
                "1",
                f"{label}: ATLAS_QWEN4_K5_HYBRID=1 + ATLAS_QWEN4_HYBRID_ALL_K=1 requires {req}=1 "
                f"(otherwise qwen4_compact_ssm_eligible() silently falls back to compact_h=false)",
            )
    if (
        env_map.get("ATLAS_QWEN4_PREFILL_NATIVE") == "1"
        and env_map.get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP") == "1"
    ):
        reason = PREFILL_NATIVE_HC_FUSED_PREP_ALLOWLIST.get(label)
        test_case.assertTrue(
            bool(reason),
            f"{label}: ATLAS_QWEN4_PREFILL_NATIVE=1 with ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1 "
            f"silently keeps hyper-connection prefill weights in 4-bit NVFP4 instead of BF16; "
            f"set ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=0 or explicitly allow-list with a reason",
        )


class RecipeMirrorParityTests(unittest.TestCase):
    def setUp(self):
        if not MIRROR.is_dir():
            self.skipTest("repro-kit exported without the top-level recipes/ mirror")

    def test_both_trees_carry_the_same_operating_files(self):
        self.assertEqual(operating_files(MIRROR), operating_files(CANONICAL))
        stray = {path.name for path in MIRROR.iterdir()} - {path.name for path in CANONICAL.iterdir()}
        self.assertEqual(stray, set(), "recipes/ files with no repro-kit/recipes/ source")

    def test_every_mirrored_recipe_is_byte_identical(self):
        for name in sorted(operating_files(CANONICAL)):
            with self.subTest(recipe=name):
                self.assertEqual((MIRROR / name).read_bytes(), (CANONICAL / name).read_bytes(),
                                 "recipes/" + name + " differs from repro-kit/recipes/" + name
                                 + "; copy the repro-kit file over the mirror")

    def test_builtin_qwen4_prefill_preconditions(self):
        builtin_dir = KIT.parent / "crates" / "spark-server" / "src" / "recipe" / "builtin"
        if not builtin_dir.is_dir():
            self.skipTest("builtin recipes directory not present in exported repro-kit")
        for path in sorted(builtin_dir.glob("*.yaml")):
            env_map = parse_yaml_atlas_env(path)
            max_ctx = parse_yaml_max_model_len(path)
            with self.subTest(recipe=path.name):
                assert_qwen4_prefill_preconditions(self, path.name, env_map)
                assert_qwen4_yarn_core16_prereqs(self, path.name, env_map, max_ctx)

    def test_every_env_recipe_and_mirror_satisfies_qwen4_prefill_preconditions(self):
        for tree_label, tree_root in (("repro-kit/recipes", CANONICAL), ("recipes", MIRROR)):
            env_files = sorted(tree_root.glob("*.env"))
            self.assertTrue(env_files, f"no .env recipes found in {tree_label}")
            for path in env_files:
                base_name = OVERLAY_ENV_BASES.get(path.name)
                if base_name is not None:
                    merged = parse_env_file(tree_root / base_name)
                    merged.update(parse_env_file(path))
                    max_ctx = parse_env_max_context(path) or parse_env_max_context(
                        tree_root / base_name
                    )
                    label = f"{tree_label}/{path.name} (layered on {base_name})"
                    with self.subTest(recipe=label):
                        assert_qwen4_prefill_preconditions(self, label, merged)
                        assert_qwen4_yarn_core16_prereqs(self, label, merged, max_ctx)
                else:
                    label = f"{tree_label}/{path.name}"
                    env_map = parse_env_file(path)
                    max_ctx = parse_env_max_context(path)
                    with self.subTest(recipe=label):
                        assert_qwen4_prefill_preconditions(self, label, env_map)
                        assert_qwen4_yarn_core16_prereqs(self, label, env_map, max_ctx)

    def test_synced_qwen4_env_recipes_match_builtin_yamls(self):
        builtin_dir = KIT.parent / "crates" / "spark-server" / "src" / "recipe" / "builtin"
        if not builtin_dir.is_dir():
            self.skipTest("builtin recipes directory not present in exported repro-kit")
        pairs = (
            (
                "flux-qwen4-35b-same-weights-int8-dspark16.env",
                "qwen4-35b-a3b-same-weights-int8-dspark16-local.yaml",
                {},
            ),
            (
                "flux-qwen4-35b-qtip-dspark16.env",
                "qwen4-35b-a3b-qtip-dspark16-local.yaml",
                {},
            ),
            (
                "flux-qwen4-35b-qtip-bf16dense.env",
                "qwen4-35b-a3b-qtip-5bpw-bf16dense-local.yaml",
                {},
            ),
            (
                "flux-qwen38-flash-next-mtp-nvfp4kv.env",
                "qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local.yaml",
                {},
            ),
        )
        for env_name, yaml_name, allowed_extra in pairs:
            with self.subTest(env=env_name, yaml=yaml_name):
                expected = parse_yaml_atlas_env(builtin_dir / yaml_name)
                expected.update(allowed_extra)
                self.assertEqual(parse_env_file(CANONICAL / env_name), expected)
                self.assertEqual(parse_env_file(MIRROR / env_name), expected)

        # Fixed expected count for the same-weights-int8 35B recipe (225 ATLAS_* + 2 FLUX_*).
        sw_yaml = parse_yaml_atlas_env(
            builtin_dir / "qwen4-35b-a3b-same-weights-int8-dspark16-local.yaml"
        )
        sw_env = parse_env_file(CANONICAL / "flux-qwen4-35b-same-weights-int8-dspark16.env")
        self.assertEqual(sw_yaml, sw_env)
        self.assertEqual(len(sw_env), 227)

    def test_every_toml_recipe_and_mirror_satisfies_prefill_native_hc_rule(self):
        for tree_label, tree_root in (("repro-kit/recipes", CANONICAL), ("recipes", MIRROR)):
            toml_files = sorted(tree_root.glob("*.toml"))
            self.assertTrue(toml_files, f"no .toml recipes found in {tree_label}")
            for path in toml_files:
                label = f"{tree_label}/{path.name}"
                env_map = parse_toml_recipe_env(path)
                with self.subTest(recipe=label):
                    assert_qwen4_prefill_preconditions(self, label, env_map)

    def test_prefill_native_hc_allowlist_is_exact_and_rejects_unlisted(self):
        builtin_dir = KIT.parent / "crates" / "spark-server" / "src" / "recipe" / "builtin"
        observed_allowlisted = set()
        if builtin_dir.is_dir():
            for path in sorted(builtin_dir.glob("*.yaml")):
                env_map = parse_yaml_atlas_env(path)
                if (
                    env_map.get("ATLAS_QWEN4_PREFILL_NATIVE") == "1"
                    and env_map.get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP") == "1"
                ):
                    observed_allowlisted.add(path.name)
        for tree_label, tree_root in (("repro-kit/recipes", CANONICAL), ("recipes", MIRROR)):
            for path in sorted(tree_root.glob("*.env")):
                base_name = OVERLAY_ENV_BASES.get(path.name)
                if base_name is not None:
                    env_map = parse_env_file(tree_root / base_name)
                    env_map.update(parse_env_file(path))
                    label = f"{tree_label}/{path.name} (layered on {base_name})"
                else:
                    env_map = parse_env_file(path)
                    label = f"{tree_label}/{path.name}"
                if (
                    env_map.get("ATLAS_QWEN4_PREFILL_NATIVE") == "1"
                    and env_map.get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP") == "1"
                ):
                    observed_allowlisted.add(label)
            for path in sorted(tree_root.glob("*.toml")):
                env_map = parse_toml_recipe_env(path)
                if (
                    env_map.get("ATLAS_QWEN4_PREFILL_NATIVE") == "1"
                    and env_map.get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP") == "1"
                ):
                    observed_allowlisted.add(f"{tree_label}/{path.name}")

        expected_keys = set(PREFILL_NATIVE_HC_FUSED_PREP_ALLOWLIST.keys())
        if not builtin_dir.is_dir():
            expected_keys = {k for k in expected_keys if not k.endswith(".yaml")}
        self.assertEqual(
            observed_allowlisted,
            expected_keys,
            "PREFILL_NATIVE_HC_FUSED_PREP_ALLOWLIST must match exactly the recipes with NATIVE=1 + HC_FUSED_PREP=1",
        )
        with self.assertRaises(AssertionError):
            assert_qwen4_prefill_preconditions(
                self,
                "synthetic-unlisted-recipe.yaml",
                {
                    "ATLAS_QWEN4_PREFILL_NATIVE": "1",
                    "ATLAS_QWEN4_PREFILL_HC_FUSED_PREP": "1",
                },
            )

    def test_qwen4_35b_qtip_dspark16_enables_native_prefill_with_bf16_hc(self):
        builtin_dir = KIT.parent / "crates" / "spark-server" / "src" / "recipe" / "builtin"
        targets = [
            ("repro-kit/recipes/flux-qwen4-35b-qtip-dspark16.env", parse_env_file(CANONICAL / "flux-qwen4-35b-qtip-dspark16.env")),
            ("recipes/flux-qwen4-35b-qtip-dspark16.env", parse_env_file(MIRROR / "flux-qwen4-35b-qtip-dspark16.env")),
        ]
        if builtin_dir.is_dir():
            targets.append(
                (
                    "qwen4-35b-a3b-qtip-dspark16-local.yaml",
                    parse_yaml_atlas_env(builtin_dir / "qwen4-35b-a3b-qtip-dspark16-local.yaml"),
                )
            )
        for label, env_map in targets:
            with self.subTest(recipe=label):
                self.assertEqual(
                    env_map.get("ATLAS_QWEN4_PREFILL_NATIVE"),
                    "1",
                    f"{label}: Qwen4-35B QTIP recipe must enable ATLAS_QWEN4_PREFILL_NATIVE=1",
                )
                self.assertEqual(
                    env_map.get("ATLAS_QWEN4_PREFILL_HC_FUSED_PREP"),
                    "0",
                    f"{label}: Qwen4-35B QTIP recipe must set ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=0 so HC prefill uses BF16",
                )


if __name__ == "__main__":
    unittest.main()
