# SPDX-License-Identifier: AGPL-3.0-only
"""Contract and runtime verification for @theapathy/flux-pi-extension."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = ROOT / "clients" / "flux-pi-extension"
PKG_JSON = EXT_DIR / "package.json"
TSCONFIG_JSON = EXT_DIR / "tsconfig.json"
INDEX_TS = EXT_DIR / "src" / "index.ts"
README_MD = EXT_DIR / "README.md"


class _MockFluxHandler(BaseHTTPRequestHandler):
    seen_headers: list[dict[str, str]] = []
    seen_decision_bodies: list[dict[str, object]] = []

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, object]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        self.__class__.seen_headers.append(
            {k.lower(): v for k, v in self.headers.items()}
        )
        if self.path == "/health":
            self._send_json(
                200,
                {"status": "ready", "model": "Qwen3.8-Flash-Next-NVFP4"},
            )
            return
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "Qwen3.8-Flash-Next-NVFP4",
                            "object": "model",
                            "max_model_len": 262144,
                        }
                    ],
                },
            )
            return
        if self.path == "/flux/modes":
            self._send_json(
                200,
                {
                    "engine": "flux-engine",
                    "active_mode": "max-prefill",
                    "scheduler": {
                        "delivered_tps": 83.5,
                        "kv_blocks_free": 14350,
                        "kv_blocks_total": 16400,
                    },
                },
            )
            return
        if self.path == "/metrics":
            metrics_text = (
                "# TYPE vllm:kv_cache_usage_perc gauge\n"
                "vllm:kv_cache_usage_perc 0.125000\n"
                'vllm:cache_config_info{block_size="16",num_gpu_blocks="16400",kv_cache_size_tokens="262400"} 1\n'
                "atlas_decode_step_ms 11.976\n"
                "atlas_decoded_tokens_total 4096\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(metrics_text)))
            self.end_headers()
            self.wfile.write(metrics_text)
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        self.__class__.seen_headers.append(
            {k.lower(): v for k, v in self.headers.items()}
        )
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path in ("/v1/decisions", "/v1/systemone"):
            self.__class__.seen_decision_bodies.append(payload)
            if not payload.get("state"):
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": "state must not be empty",
                            "type": "invalid_request_error",
                            "param": "state",
                            "code": None,
                        }
                    },
                )
                return
            questions = payload.get("questions", {})
            if isinstance(questions, dict) and "bad_topic" in questions:
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": "choice question 'bad_topic' must define 1..=255 option keys",
                            "type": "invalid_request_error",
                            "param": "questions.bad_topic",
                            "code": None,
                        }
                    },
                )
                return
            answers = {
                "topic": {
                    "type": "choice",
                    "choice": "praise",
                    "probabilities": {"praise": 0.91, "complaint": 0.09},
                    "confidence": 0.569,
                },
                "recommend": {
                    "type": "noul",
                    "noul": 0.96,
                },
                "satisfaction": {
                    "type": "score",
                    "score": 2.82,
                    "probabilities": {
                        "0": 0.01,
                        "1": 0.03,
                        "2": 0.09,
                        "3": 0.87,
                    },
                    "confidence": 0.654,
                    "legend": {
                        "0": "Unhappy",
                        "1": "Neutral",
                        "2": "Happy",
                        "3": "Delighted",
                    },
                },
            }
            self._send_json(
                200,
                {
                    "object": "decisions",
                    "model": "Qwen3.8-Flash-Next-NVFP4",
                    "answers": answers,
                    "decisions": answers,
                    "usage": {"input_tokens": 148, "output_tokens": 0},
                },
            )
            return
        self._send_json(404, {"error": {"message": "not found"}})


class FluxPiExtensionTests(unittest.TestCase):
    def test_package_json_declares_pi_and_ohmypi_extension_manifests(self) -> None:
        self.assertTrue(PKG_JSON.is_file(), f"missing {PKG_JSON}")
        pkg = json.loads(PKG_JSON.read_text(encoding="utf-8"))
        self.assertEqual(pkg["name"], "@theapathy/flux-pi-extension")
        self.assertEqual(pkg["type"], "module")
        self.assertEqual(pkg["main"], "./src/index.ts")
        self.assertEqual(pkg["types"], "./src/index.ts")
        self.assertIn("./src/index.ts", pkg["pi"]["extensions"])
        self.assertIn("./src/index.ts", pkg["omp"]["extensions"])
        self.assertIn("./src/index.ts", pkg["extensions"])
        self.assertEqual(pkg["exports"]["."]["default"], "./src/index.ts")

    def test_tsconfig_enables_strict_bundler_module_checking(self) -> None:
        self.assertTrue(TSCONFIG_JSON.is_file(), f"missing {TSCONFIG_JSON}")
        tsconfig = json.loads(TSCONFIG_JSON.read_text(encoding="utf-8"))
        compiler_opts = tsconfig["compilerOptions"]
        self.assertTrue(compiler_opts["strict"])
        self.assertTrue(compiler_opts["noImplicitAny"])
        self.assertTrue(compiler_opts["noEmit"])
        self.assertIn("src/**/*.ts", tsconfig["include"])

    def test_typescript_source_exports_provider_wire_modes_and_decide_contract(self) -> None:
        self.assertTrue(INDEX_TS.is_file(), f"missing {INDEX_TS}")
        src = INDEX_TS.read_text(encoding="utf-8")
        for token in (
            'export const FLUX_PROVIDER_ID = "flux"',
            'export const DEFAULT_FLUX_BASE_URL = "http://127.0.0.1:8899"',
            "export const FALLBACK_FLUX_PORT = 8888",
            "export const DEFAULT_MAX_TOKENS = 65536",
            "/v1/models",
            "/health",
            "/metrics",
            "/v1/decisions",
            "FLUX_BASE_URL",
            "FLUX_API_KEY",
            "FLUX_THINKING",
            "enable_thinking",
            "chat_template_kwargs",
            "openai-completions",
            "anthropic-messages",
            "export async function decide",
            "export default async function fluxPiExtension",
            "pi.registerProvider(FLUX_PROVIDER_ID, config)",
        ):
            self.assertIn(token, src, f"index.ts missing required contract token: {token}")

    def test_readme_documents_pi_and_ohmypi_install_env_and_decide(self) -> None:
        self.assertTrue(README_MD.is_file(), f"missing {README_MD}")
        readme = README_MD.read_text(encoding="utf-8")
        for snippet in (
            "@theapathy/flux-pi-extension",
            "pi install npm:@theapathy/flux-pi-extension",
            "pi -e ./clients/flux-pi-extension/src/index.ts",
            "omp -e ./clients/flux-pi-extension/src/index.ts",
            "FLUX_BASE_URL",
            "FLUX_API_KEY",
            "FLUX_THINKING",
            "FLUX_WIRE_MODE",
            "decide(",
            "/v1/decisions",
        ):
            self.assertIn(snippet, readme, f"README.md missing documentation snippet: {snippet}")

    def test_live_extension_provider_discovery_and_decide_against_mock_server(self) -> None:
        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node runtime unavailable")

        _MockFluxHandler.seen_headers = []
        _MockFluxHandler.seen_decision_bodies = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockFluxHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            script = f"""
import fluxPiExtension, {{
  buildFluxProviderConfig,
  decide,
  FluxDecisionError,
}} from {json.dumps(INDEX_TS.as_uri())};

const registered = [];
const fakePi = {{
  registerProvider(name, cfg) {{
    registered.push({{ name, cfg }});
  }},
}};

await fluxPiExtension(fakePi);
const anthropicCfg = await buildFluxProviderConfig({{ wireMode: "anthropic" }});

const decision = await decide({{
  state: "Order arrived early and works great!",
  questions: {{
    topic: {{ type: "choice", instructions: "Topic", criteria: {{ praise: "Good", complaint: null }} }},
    recommend: {{ type: "noul", instructions: "Recommend?" }},
    satisfaction: {{ type: "score", instructions: "Score", criteria: ["Unhappy", "Neutral", "Happy", "Delighted"] }},
  }},
}});

let caughtParam = null;
let caughtStatus = null;
try {{
  await decide({{
    state: "Test invalid question",
    questions: {{
      bad_topic: {{ type: "choice", criteria: {{}} }},
    }},
  }});
}} catch (err) {{
  if (err instanceof FluxDecisionError) {{
    caughtParam = err.param;
    caughtStatus = err.status;
  }}
}}

console.log(JSON.stringify({{
  providerCount: registered.length,
  providerName: registered[0].name,
  openaiBaseUrl: registered[0].cfg.baseUrl,
  openaiApi: registered[0].cfg.api,
  anthropicBaseUrl: anthropicCfg.baseUrl,
  anthropicApi: anthropicCfg.api,
  model: registered[0].cfg.models[0],
  decision,
  caughtParam,
  caughtStatus,
}}));
"""
            env = dict(os.environ)
            env["FLUX_BASE_URL"] = f"http://127.0.0.1:{port}"
            env["FLUX_API_KEY"] = "sk-flux-unit-test"
            env["FLUX_THINKING"] = "0"

            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", script],
                cwd=str(EXT_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            out = json.loads(proc.stdout.strip())
            self.assertEqual(out["providerCount"], 1)
            self.assertEqual(out["providerName"], "flux")
            self.assertEqual(out["openaiBaseUrl"], f"http://127.0.0.1:{port}/v1")
            self.assertEqual(out["openaiApi"], "openai-completions")
            self.assertEqual(out["anthropicBaseUrl"], f"http://127.0.0.1:{port}")
            self.assertEqual(out["anthropicApi"], "anthropic-messages")

            model = out["model"]
            self.assertEqual(model["id"], "Qwen3.8-Flash-Next-NVFP4")
            self.assertEqual(model["maxTokens"], 65536)
            self.assertEqual(model["contextWindow"], 262144)
            self.assertFalse(model["reasoning"])
            self.assertEqual(
                model["compat"]["extraBody"]["chat_template_kwargs"]["enable_thinking"],
                False,
            )
            self.assertIn("mode=max-prefill", model["name"])
            self.assertIn("KV 256K tok (13% used)", model["name"])
            self.assertIn("83.5 tok/s", model["name"])
            self.assertEqual(model["details"]["kvPoolTokens"], 262400)
            self.assertEqual(model["details"]["activeMode"], "max-prefill")
            self.assertAlmostEqual(model["details"]["tokensPerSecond"], 83.5)

            self.assertEqual(out["decision"]["answers"]["topic"]["choice"], "praise")
            self.assertAlmostEqual(out["decision"]["answers"]["recommend"]["noul"], 0.96)
            self.assertAlmostEqual(out["decision"]["answers"]["satisfaction"]["score"], 2.82)
            self.assertEqual(out["decision"]["usage"]["output_tokens"], 0)
            self.assertEqual(out["caughtStatus"], 400)
            self.assertEqual(out["caughtParam"], "questions.bad_topic")

            self.assertTrue(
                any(
                    h.get("authorization") == "Bearer sk-flux-unit-test"
                    and h.get("x-api-key") == "sk-flux-unit-test"
                    for h in _MockFluxHandler.seen_headers
                ),
                "FLUX_API_KEY headers were not transmitted to Flux server",
            )
        finally:
            server.shutdown()
            server.server_close()

    def test_default_discovery_falls_back_from_8899_to_8888_when_env_unset(self) -> None:
        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node runtime unavailable")

        script = f"""
import {{ discoverFluxServer }} from {json.dumps(INDEX_TS.as_uri())};

const probed = [];
const fakeFetch = async (url) => {{
  const href = String(url);
  probed.push(href);
  if (href.startsWith("http://127.0.0.1:8899")) {{
    throw new Error("ECONNREFUSED 8899");
  }}
  return new Response(
    JSON.stringify({{ status: "ready", model: "Qwen3.8-Fallback-8888" }}),
    {{ status: 200, headers: {{ "Content-Type": "application/json" }} }},
  );
}};

const discovered = await discoverFluxServer({{ fetchImpl: fakeFetch }});
console.log(JSON.stringify({{ probed, discovered }}));
"""
        env = {k: v for k, v in os.environ.items() if k != "FLUX_BASE_URL"}
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", script],
            cwd=str(EXT_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip())
        self.assertEqual(
            out["probed"],
            [
                "http://127.0.0.1:8899/health",
                "http://127.0.0.1:8888/health",
            ],
        )
        self.assertEqual(out["discovered"]["origin"], "http://127.0.0.1:8888")
        self.assertTrue(out["discovered"]["reachable"])
        self.assertEqual(out["discovered"]["readyModel"], "Qwen3.8-Fallback-8888")


if __name__ == "__main__":
    unittest.main()
