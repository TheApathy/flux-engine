# SPDX-License-Identifier: AGPL-3.0-only
"""The top-level recipes/ mirror must match repro-kit/recipes/ byte for byte.

The image, launcher (flux-autodetect), suite, gates and their tests read
repro-kit/recipes/. The host-side scripts/flux_env_bridge.sh and the operator
docs read recipes/. A recipe edited in one tree only (9.15.3.1 shipped
MTP_CONF=0.6 in repro-kit/recipes/ while recipes/ kept 0) gives host and
container different policies under the same mode name.
"""

from pathlib import Path
import unittest

KIT = Path(__file__).resolve().parents[1]
CANONICAL = KIT / "recipes"
MIRROR = KIT.parent / "recipes"
# Each tree keeps its own index page; only operating files are mirrored.
MIRRORED_SUFFIXES = (".env", ".argv", ".toml")


def operating_files(root):
    return {path.name for path in root.iterdir() if path.is_file() and path.suffix in MIRRORED_SUFFIXES}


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
            text = path.read_text(encoding="utf-8")
            env_map = {}
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("ATLAS_") and ":" in stripped:
                    k, v = stripped.split(":", 1)
                    env_map[k.strip()] = v.strip().strip('"').strip("'")
            with self.subTest(recipe=path.name):
                if env_map.get("ATLAS_QWEN4_PREFILL_MOE_COMPACT_T") == "1":
                    self.assertEqual(
                        env_map.get("ATLAS_UNIFIED_MOE_LAYOUT"),
                        "1",
                        f"{path.name}: ATLAS_QWEN4_PREFILL_MOE_COMPACT_T=1 requires ATLAS_UNIFIED_MOE_LAYOUT=1",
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
                        self.assertEqual(
                            env_map.get(req),
                            "1",
                            f"{path.name}: ATLAS_QWEN4_PREFILL_WIDE requires {req}=1",
                        )
                if env_map.get("ATLAS_QWEN4_PREFILL_QSA_FP8", "") not in ("", "0", "off"):
                    self.assertEqual(
                        env_map.get("ATLAS_QWEN4_PREFILL_QSA_V2"),
                        "1",
                        f"{path.name}: ATLAS_QWEN4_PREFILL_QSA_FP8 requires ATLAS_QWEN4_PREFILL_QSA_V2=1",
                    )
                if env_map.get("ATLAS_QWEN4_BATCHED_K5") == "1":
                    for req in ("ATLAS_QWEN4_VERIFY_OPROJ_ROWS", "ATLAS_MOE_T_LANES"):
                        self.assertEqual(
                            env_map.get(req),
                            "1",
                            f"{path.name}: ATLAS_QWEN4_BATCHED_K5=1 requires {req}=1",
                        )
                if env_map.get("ATLAS_QWEN4_PREFILL_MHC_GATEPRE") == "1":
                    self.assertEqual(
                        env_map.get("ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8"),
                        "1",
                        f"{path.name}: ATLAS_QWEN4_PREFILL_MHC_GATEPRE=1 requires ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8=1",
                    )


if __name__ == "__main__":
    unittest.main()
