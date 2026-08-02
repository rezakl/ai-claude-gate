# AI Gateway

Fast, lightweight OpenAI-compatible proxy gateway.

A single small FastAPI app; **everything operational lives in `gateway.ini`**:
providers, model groups (load balancing), fallback chains, timeouts and auth.
Secrets stay in `.env`.

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # fill in OPENROUTER_API_KEY
python gateway.py      # http://127.0.0.1:4000
```

Optional: `python gateway.py --config other.ini` or set `GATEWAY_CONFIG`.

## Configuration (`gateway.ini`)

```ini
[gateway]
port = 4000
routing_strategy = simple-shuffle   # or least-busy, latency-based-routing
api_key = ${GATEWAY_API_KEY}        # empty = open gateway

[provider:openrouter]
api_base = ${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}
api_key = ${OPENROUTER_API_KEY}

[model:free]                        # a load-balanced group
deployments =
    openrouter:nvidia/nemotron-3.5-lightning:free | 3
    openrouter:liquid/lfm-3-1.7b:free | 2
    openrouter:openrouter/free | 1

[fallbacks]
free = liquid/lfm-3-1.7b:free, openrouter/free
```

- **Load balancing** — list multiple `provider:model` lines under one `[model:<group>]`.
  The optional `| weight` controls share under `simple-shuffle`.
  Every deployment is also callable directly by its raw model ID.
- **Fallbacks** — `primary = target1, target2, ...`; all names must be model groups
  (raw model IDs are registered automatically).
- **Secrets** — `${VAR}` and `${VAR:-default}` expand from the environment / `.env`.

Ships with groups `free` (OpenRouter free models) and `fast` (latency-first mix).

## Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Status, provider keys, and routing strategy |
| `GET` | `/v1/models` | All model groups and direct model IDs |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (streaming supported) |
| `POST` | `/v1/messages` | Anthropic Messages passthrough (Claude Code / Anthropic SDK) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token counting (proxied or local estimate) |

## Example

```bash
curl http://127.0.0.1:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -d '{"model": "free", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Streaming: add `"stream": true` — standard SSE (`data: ...` / `data: [DONE]`).

## Claude Code / Anthropic SDK

`POST /v1/messages` is a transparent Anthropic Messages passthrough. The gateway
rewrites only the `model` field; headers (`anthropic-version`, `anthropic-beta`),
tools, system blocks, images and SSE bytes are forwarded untouched. Streaming and
failover are supported: retryable failures (408/429/5xx or a connection error) move
to the next configured target before any bytes reach the client.

Claude model names are **never** forwarded to `anthropic/claude-*` — they must match
an alias in `[anthropic] map`. Unmapped Claude models are rejected with `400`.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
export ANTHROPIC_AUTH_TOKEN=$GATEWAY_API_KEY   # or ANTHROPIC_API_KEY
claude
```

Both `Authorization: Bearer` and `x-api-key` authenticate against the gateway, which
accepts either header.

Default mapping (cheap upstreams — see `gateway.ini`):

| Alias | Primary | Fallback |
| :--- | :--- | :--- |
| `claude-opus-*` | `openrouter:nvidia/nemotron-3.5-super-vl:free` | `openrouter:nvidia/nemotron-3.5-lightning:free` |
| `claude-sonnet-*` | `openrouter:nvidia/nemotron-3.5-super-vl:free` | `openrouter:nvidia/nemotron-3.5-lightning:free` |
| `claude-haiku-*` | `openrouter:nvidia/nemotron-3.5-lightning:free` | `openrouter:liquid/lfm-3-1.7b:free` |

Auth/permission errors (401/403), rate limits and 5xx are provider-specific, so they
trigger the next target; the failed provider is cooled down for 60 s and skipped on
subsequent requests.

Matching is tier-based, so dated IDs (`claude-3-5-sonnet-20241022`) and
`anthropic/claude-sonnet-4.5` also resolve. `anthropic.passthrough = off` refuses any
model without a mapping; turn it on to forward non-Claude model IDs to
`anthropic.default_provider` unchanged.

`/v1/messages/count_tokens` proxies the first upstream that implements it
(OpenRouter returns 404), then falls back to a local estimate.

> `anthropic_base` is separate from `api_base` in `[provider:*]`: OpenRouter's
> Anthropic base is `https://openrouter.ai/api`. Do not use the OpenAI `/api/v1`
> base for `/v1/messages`.

## Point existing clients at it

Set `OPENAI_BASE_URL=http://127.0.0.1:4000/v1` (and `OPENAI_API_KEY=<GATEWAY_API_KEY>`
if auth is enabled) in any OpenAI-compatible client.
