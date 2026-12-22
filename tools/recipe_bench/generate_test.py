# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only tests for generate.py. No GPU, no server, no network."""
import textwrap

import generate


def parse(yaml_text: str) -> dict:
    import yaml

    return yaml.safe_load(textwrap.dedent(yaml_text))


def test_env_reads_the_atlas_env_block_verbatim():
    recipe = parse(
        """
        defaults: {}
        atlas:
          env:
            ATLAS_FOO: "1"
            ATLAS_BAR: "0"
        """
    )
    assert generate.build_env(recipe) == ["ATLAS_FOO=1", "ATLAS_BAR=0"]


def test_env_handles_null_value_as_empty_string():
    recipe = parse(
        """
        defaults: {}
        atlas:
          env:
            ATLAS_EMPTY:
        """
    )
    assert generate.build_env(recipe) == ["ATLAS_EMPTY="]


def test_argv_underscore_keys_are_hyphenated():
    recipe = parse(
        """
        defaults:
          max_batch_size: 1
          kv_cache_dtype: nvfp4
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    assert "--max-batch-size" in argv
    assert "--kv-cache-dtype" in argv
    assert "max_batch_size" not in " ".join(argv)


def test_argv_applies_renames():
    recipe = parse(
        """
        defaults:
          max_model_len: 4096
          host: 0.0.0.0
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    assert "--max-seq-len" in argv
    assert "--bind" in argv
    assert "--max-model-len" not in argv
    assert "--host" not in argv


def test_argv_presence_only_flags_carry_no_value():
    """The bug this test exists to catch: a presence-only flag's true/false
    value must never be emitted as a second token. An earlier draft of this
    generator listed 'qwen4_qsa' (underscored) in PRESENCE, but PRESENCE is
    checked against the flag name AFTER hyphenation ('qwen4-qsa'), so the
    membership test silently failed and `--qwen4-qsa true` came out as two
    argv tokens instead of the bare flag. Caught here before the tool ever
    touched a real server — the mismatch was found by inspecting the argv
    output, not by a GPU run."""
    recipe = parse(
        """
        defaults:
          qwen4_qsa: true
          dflash: true
          no_tui: true
          max_batch_size: 1
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    assert "--qwen4-qsa" in argv
    assert "--dflash" in argv
    # presence flags contribute exactly one token each: the flag itself,
    # never followed by "true"/"false" as a second token.
    for flag in ("--qwen4-qsa", "--dflash"):
        i = argv.index(flag)
        assert i + 1 == len(argv) or not argv[i + 1] in ("true", "false"), (
            f"{flag} was followed by a value token; presence flags take none"
        )


def test_argv_presence_only_flags_omitted_when_false():
    recipe = parse(
        """
        defaults:
          dflash: false
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    assert "--dflash" not in argv


def test_argv_override_replaces_a_default():
    recipe = parse(
        """
        defaults:
          port: 8888
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", ["port=8897"])
    i = argv.index("--port")
    assert argv[i + 1] == "8897"


def test_argv_override_del_removes_a_default():
    recipe = parse(
        """
        defaults:
          port: 8888
          max_batch_size: 1
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", ["port=DEL"])
    assert "--port" not in argv
    assert "--max-batch-size" in argv


def test_argv_always_carries_model_from_path_and_no_tui():
    recipe = parse("defaults: {}")
    argv = generate.build_argv(recipe, "/models/qwen", "m", [])
    assert argv[:5] == ["serve", "--model-from-path", "/models/qwen", "--model-name", "m"]
    assert "--no-tui" in argv


def test_env_and_argv_do_not_cross_contaminate():
    """defaults: overrides must never leak into the env: output — env mode
    doesn't take overrides as meaningful input at all."""
    recipe = parse(
        """
        defaults:
          port: 8888
        atlas:
          env:
            ATLAS_FOO: "1"
        """
    )
    assert generate.build_env(recipe) == ["ATLAS_FOO=1"]


def test_argv_presence_covers_speculative_and_confidence_early_stop():
    recipe = parse(
        """
        defaults:
          speculative: true
          disable_confidence_early_stop: true
          enable_prefix_caching: false
          max_batch_size: 1
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    assert "--speculative" in argv
    assert "--disable-confidence-early-stop" in argv
    assert "--enable-prefix-caching" not in argv
    for flag in ("--speculative", "--disable-confidence-early-stop"):
        i = argv.index(flag)
        assert i + 1 == len(argv) or argv[i + 1] not in ("true", "false"), (
            f"{flag} was followed by a value token"
        )


def test_builtin_recipes_emit_no_boolean_values_after_presence_flags():
    from pathlib import Path
    import yaml

    builtin_dir = Path(__file__).resolve().parents[2] / "crates/spark-server/src/recipe/builtin"
    yamls = sorted(builtin_dir.glob("*.yaml"))
    assert yamls, f"no built-in recipes found under {builtin_dir}"
    for path in yamls:
        recipe = yaml.safe_load(path.read_text())
        argv = generate.build_argv(recipe, "/models/m", "m", [])
        for i, tok in enumerate(argv):
            if tok.startswith("--") and tok[2:] in generate.PRESENCE:
                assert i + 1 == len(argv) or argv[i + 1] not in ("true", "false"), (
                    f"{path.name}: {tok} followed by {argv[i + 1]!r}"
                )


def test_argv_presence_covers_experimental_dflash_prefix_caching_and_quant_draft_verify():
    recipe = parse(
        """
        defaults:
          dflash: true
          experimental_dflash_prefix_caching: true
          quant_draft_bf16_verify: true
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    for flag in ("--experimental-dflash-prefix-caching", "--quant-draft-bf16-verify"):
        assert flag in argv
        i = argv.index(flag)
        assert i + 1 == len(argv) or argv[i + 1] not in ("true", "false"), (
            f"{flag} must not carry a boolean value token"
        )


def test_argv_emits_world_size_from_min_nodes_when_gt_one():
    recipe = parse(
        """
        min_nodes: 4
        defaults:
          tensor_parallel: 4
        """
    )
    argv = generate.build_argv(recipe, "/models/m", "m", [])
    i = argv.index("--world-size")
    assert argv[i + 1] == "4"
    assert argv[argv.index("--tp-size") + 1] == "4"
    # Overrides can replace or remove the derived world_size.
    argv_del = generate.build_argv(recipe, "/models/m", "m", ["world_size=DEL"])
    assert "--world-size" not in argv_del
    # Single-node recipes do not emit --world-size.
    single = parse("min_nodes: 1\ndefaults: {}\n")
    assert "--world-size" not in generate.build_argv(single, "/models/m", "m", [])


def test_cli_env_mode_prints_nothing_when_atlas_env_is_empty(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    recipe_file = tmp_path / "empty_env.yaml"
    recipe_file.write_text("defaults:\n  port: 8888\n", encoding="utf-8")
    script = Path(__file__).resolve().parent / "generate.py"
    proc = subprocess.run(
        [sys.executable, str(script), str(recipe_file), "/models/m", "m", "env"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout == ""
