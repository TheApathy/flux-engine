# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4.1 launcher profile: DeepSeek's published shards and converted packs differ."""

import contextlib
import importlib.machinery
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "repro-kit" / "flux-autodetect"
EXPERT = "layers.0.ffn.experts.0.w1.weight"
BUILTIN = ROOT / "crates/spark-server/src/recipe/builtin/deepseek-v4.1-flash-1214-single-spark.yaml"


def _load_flux_autodetect():
    loader = importlib.machinery.SourceFileLoader("flux_autodetect_dsv41_published", str(SCRIPT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


flux_autodetect = _load_flux_autodetect()


@contextlib.contextmanager
def _checkpoint(tensors, pack=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        index = {"weight_map": {name: "model-00001.safetensors" for name in tensors}}
        (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        if pack:
            (root / pack).mkdir()
            (root / pack / "manifest.json").write_text("{}", encoding="utf-8")
        yield root


def _plan(path):
    info = {
        "kernel_target": "deepseek-v4.1",
        "selected_binary": "/opt/flux/bin/flux-server-universal",
        "path": str(path),
        "name": "DeepSeek-V4.1-Flash-1214",
        "ple_dir": None,
        "speculative": {"mode": "none"},
        "recommended_max_seq_len": 65536,
        "max_position_embeddings": 1048576,
    }
    hardware = {"hardware_recipe": "flux-v9-max-prefill.env", "unified_memory_architecture": True}
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(flux_autodetect, "detect_hardware_topology", return_value=hardware),
    ):
        return flux_autodetect.build_launch_plan(info, "auto", [])


class Dsv41PublishedProfileTests(TestCase):
    def test_published_shards_get_their_own_recipe(self):
        with _checkpoint([EXPERT]) as root:
            plan = _plan(root)
            self.assertEqual(plan["recipe_file"], "flux-dsv41-1214-single-spark.env")
            self.assertEqual(plan["env"]["ATLAS_DSV41_DSPARK"], "1")
            self.assertEqual(plan["env"]["ATLAS_DSV41_CHUNK"], "8192")
            self.assertNotIn("ATLAS_DSV41_PACKED_KEEP", plan["env"])
            self.assertEqual(plan["env"]["ATLAS_DSV41_MODEL_DIR"], str(root))

    def test_a_pack_beside_the_shards_takes_precedence(self):
        for pack in flux_autodetect.DSV41_PACK_SUBDIRS:
            with self.subTest(pack=pack), _checkpoint([EXPERT], pack=pack) as root:
                self.assertEqual(_plan(root)["recipe_file"], "flux-dsv41-k124.env")

    def test_a_checkpoint_without_its_experts_keeps_the_pack_recipe(self):
        with _checkpoint(["layers.0.ffn.shared_experts.w1.weight"]) as root:
            self.assertEqual(_plan(root)["recipe_file"], "flux-dsv41-k124.env")
        self.assertEqual(_plan("/nonexistent")["recipe_file"], "flux-dsv41-k124.env")

    def test_the_summary_names_the_drafter_the_recipe_turns_on(self):
        with _checkpoint([EXPERT]) as root:
            profile = flux_autodetect.launch_profile("deepseek-v4.1", root)
            self.assertIn("DSpark speculation", flux_autodetect.profile_mode_summary(profile, False))
        pack = flux_autodetect.launch_profile("deepseek-v4.1", "/nonexistent")
        self.assertIn("target-only decode", flux_autodetect.profile_mode_summary(pack, False))

    def test_recipe_matches_the_builtin(self):
        builtin = {}
        for line in BUILTIN.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition(": ")
            if sep and key.startswith(("ATLAS_", "FLUX_")):
                builtin[key] = value.strip('"')
        self.assertTrue(builtin)
        for base in (ROOT / "recipes", ROOT / "repro-kit" / "recipes"):
            with self.subTest(base=base.name):
                lines = (base / "flux-dsv41-1214-single-spark.env").read_text(encoding="utf-8").splitlines()
                env = dict(l.split("=", 1) for l in lines if l and not l.startswith("#"))
                self.assertEqual(env, builtin)
