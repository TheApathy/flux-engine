# `@theapathy/flux-pi-extension`

Native **Flux Engine** provider extension for [`pi`](https://github.com/badlogic/pi-mono) (`pi-coding-agent`) and [`ohmypi`](https://github.com/can1357/oh-my-pi) (`omp`), plus a typed client for Flux's zero-decode `/v1/decisions` & `/v1/systemone` calibrated rubric API.

## Highlights

- **Zero-Config Local Discovery:** Probes `FLUX_BASE_URL` (default `http://127.0.0.1:8899`, with automatic fallback to `http://127.0.0.1:8888`) across `/health`, `/v1/models`, `/metrics`, and `/flux/modes`.
- **Live GB10 Telemetry in Model Picker:** Displays active recipe mode (`max-prefill`, `interactive`, `agent`), KV cache pool capacity & utilization, and live decode `tok/s` directly in model details.
- **Full 64K Output & Thinking Control:** Configures `maxTokens: 65536` and maps `FLUX_THINKING` directly to `chat_template_kwargs.enable_thinking`.
- **Dual Wire Protocols:** Supports both OpenAI Chat Completions (`/v1/chat/completions`, default) and Anthropic Messages (`/v1/messages`) via `FLUX_WIRE_MODE`.
- **Zero-Decode Calibrated Decisions (`decide()`):** Typed helper for `POST /v1/decisions` (`choice`, `noul`, and `score` rubrics evaluated in a single prefill pass with `output_tokens: 0`).

## Installation

### `pi` (`pi-coding-agent`)

Install from npm or load directly from a local Flux Engine checkout:

```bash
# Install via pi package manager
pi install npm:@theapathy/flux-pi-extension

# Or run directly from the repository checkout
pi -e ./clients/flux-pi-extension/src/index.ts --model flux/Qwen3.8-Flash-Next-NVFP4
```

To enable globally in `~/.pi/agent/settings.json`:

```json
{
  "extensions": [
    "/path/to/flux-engine/clients/flux-pi-extension/src/index.ts"
  ]
}
```

### `ohmypi` (`omp`)

Load via `-e` / `--extension` or symlink into `~/.omp/agent/extensions/`:

```bash
# One-off session
omp -e ./clients/flux-pi-extension/src/index.ts --model flux/Qwen3.8-Flash-Next-NVFP4

# Persistent global install for omp
ln -sf "$(pwd)/clients/flux-pi-extension/src/index.ts" ~/.omp/agent/extensions/flux.ts
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `FLUX_BASE_URL` | `http://127.0.0.1:8899` (fallback `:8888`) | Base URL of the running `flux-server` / `spark` instance |
| `FLUX_API_KEY` | *(unset)* | Optional API key sent as `Authorization: Bearer` and `x-api-key` |
| `FLUX_THINKING` | *(server default)* | Set `1`/`true` or `0`/`false` to pass `chat_template_kwargs.enable_thinking` |
| `FLUX_WIRE_MODE` | `openai` | `openai` (`/v1/chat/completions`) or `anthropic` (`/v1/messages`) |
| `FLUX_MODE` | `auto` | Fallback active mode label when `/flux/modes` is unavailable |

## Zero-Decode `decide()` Usage

```ts
import { decide } from "@theapathy/flux-pi-extension";

const result = await decide({
  state: "Order #9941 arrived two days early and works flawlessly.",
  questions: {
    topic: {
      type: "choice",
      instructions: "Classify the primary customer topic",
      criteria: {
        praise: "Compliments product quality or shipping speed",
        complaint: null,
      },
    },
    recommend: {
      type: "noul",
      instructions: "Would the customer recommend us to a colleague?",
      criteria: {
        false: "Expresses frustration or hesitation",
        true: "Expresses clear satisfaction",
      },
    },
    satisfaction: {
      type: "score",
      instructions: "Rate overall customer satisfaction",
      criteria: ["Unhappy", "Neutral", "Happy", "Delighted"],
    },
  },
});

console.log(result.answers.topic.choice, result.answers.topic.confidence);
console.log(result.answers.recommend.noul);
console.log(result.answers.satisfaction.score, result.usage); // { input_tokens: ..., output_tokens: 0 }
```
