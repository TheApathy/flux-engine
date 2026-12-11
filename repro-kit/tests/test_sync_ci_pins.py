# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for repro-kit/scripts/sync_ci_pins.py."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
SCRIPT = KIT / "scripts" / "sync_ci_pins.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("sync_ci_pins", str(SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SyncCiPinsTests(unittest.TestCase):
    def test_repo_pins_are_in_sync(self):
        mod = _load_mod()
        drifts, logs = mod.sync_all_pins(KIT.parent, write=False)
        self.assertEqual(drifts, 0, "\n".join(logs))
        self.assertGreaterEqual(len(logs), 12)


if __name__ == "__main__":
    unittest.main()
