"""Fast, lightweight OpenAI-compatible proxy gateway.

Configuration lives in gateway.ini: providers, model groups (load balancing),
fallback chains, timeouts and auth. Secrets stay in .env.

Run with:

    python gateway.py                    # reads gateway.ini
    python gateway.py --config other.ini
    uvicorn gateway:app --port 4000
"""

from __future__ import annotations

import argparse
import configparser
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from litellm import Router

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "gateway.ini"

load_dotenv(BASE_DIR / ".env")
log = logging.getLogger("gateway")


# ---------------------------------------------------------------------------
# INI configuration
# ---------------------------------------------------------------------------
class ConfigError(ValueError):
    pass


@dataclass
class Provider:
    name: str
    api_base: str = ""
    api_key: str = ""
    anthropic_base: str = ""


@dataclass
class Deployment:
    provider: str
    model: str
    weight: int | None = None


@dataclass
class AnthropicTarget:
    """One upstream that can serve an Anthropic Messages request."""

    provider: str
    model: str


@dataclass
class AnthropicConfig:
    enabled: bool = True
    passthrough: bool = False
    default_provider: str = "openrouter"
    # alias -> ordered targets (first = primary, rest = fallbacks)
    aliases: dict[str, list[AnthropicTarget]] = field(default_factory=dict)


@dataclass
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 4000
    request_timeout: float = 60.0
    max_retries: int = 2
    allowed_fails: int = 2
    cooldown_time: float = 30.0
    routing_strategy: str = "simple-shuffle"
    api_key: str = ""
    providers: dict[str, Provider] = field(default_factory=dict)
    model_groups: dict[str, list[Deployment]] = field(default_factory=dict)
    fallbacks: list[dict[str, list[str]]] = field(default_factory=list)
    anthropic: AnthropicConfig = field(default_factory=AnthropicConfig)


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: str) -> str:
    """Expand ${ENV_VAR} and ${ENV_VAR:-default} (INI interpolation disabled)."""

    def repl(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1), match.group(2) or "")

    return _ENV_PATTERN.sub(repl, value.strip())


def _as_int(value: str, name: str) -> int:
    try:
        return int(value.strip())
    except ValueError:
        raise ConfigError(f"'{name}' must be an integer, got {value!r}") from None


def _as_float(value: str, name: str) -> float:
    try:
        return float(value.strip())
    except ValueError:
        raise ConfigError(f"'{name}' must be a number, got {value!r}") from None


def _as_bool(value: str, name: str) -> bool:
    raw = value.strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"'{name}' must be true/false, got {value!r}")


def _parse_deployment(raw: str, providers: dict[str, Provider]) -> Deployment:
    """Parse 'provider:model' or 'provider:model | weight'."""
    head, _, weight_raw = raw.partition("|")
    provider, sep, model = head.strip().partition(":")
    if not sep or not provider or not model:
        raise ConfigError(f"Invalid deployment {raw!r}; expected 'provider:model'")
    if provider not in providers:
        raise ConfigError(
            f"Unknown provider '{provider}' in deployment {raw!r}; "
            f"known providers: {', '.join(sorted(providers)) or '(none)'}"
        )
    weight = _as_int(weight_raw, f"weight for {raw!r}") if weight_raw.strip() else None
    if weight is not None and weight <= 0:
        raise ConfigError(f"Weight for {raw!r} must be > 0")
    return Deployment(provider=provider, model=model.strip(), weight=weight)


def _parse_anthropic_targets(
    raw: str, providers: dict[str, Provider]
) -> list[AnthropicTarget]:
    """Parse 'provider:model | provider:model | ...' into an ordered target list."""
    targets: list[AnthropicTarget] = []
    for piece in raw.split("|"):
        item = piece.strip()
        if not item:
            continue
        provider, sep, model = item.partition(":")
        provider, model = provider.strip(), model.strip()
        if not sep or not provider or not model:
            raise ConfigError(f"Invalid Anthropic target {item!r}; expected 'provider:model'")
        if provider not in providers:
            raise ConfigError(
                f"Unknown provider '{provider}' in Anthropic target {item!r}; "
                f"known providers: {', '.join(sorted(providers)) or '(none)'}"
            )
        targets.append(AnthropicTarget(provider=provider, model=model))
    if not targets:
        raise ConfigError(f"Anthropic mapping {raw!r} has no targets")
    return targets


def load_config(path: str | Path = DEFAULT_CONFIG) -> GatewayConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    parser = configparser.ConfigParser(interpolation=None, strict=True, delimiters=("=",))
    try:
        with path.open(encoding="utf-8") as fh:
            parser.read_file(fh)
    except configparser.Error as exc:
        raise ConfigError(f"Invalid INI in {path}: {exc}") from exc

    cfg = GatewayConfig()
    gateway = parser["gateway"] if parser.has_section("gateway") else {}
    cfg.host = gateway.get("host", cfg.host).strip()
    cfg.port = _as_int(gateway.get("port", str(cfg.port)), "gateway.port")
    cfg.request_timeout = _as_float(
        gateway.get("request_timeout", str(cfg.request_timeout)), "gateway.request_timeout"
    )
    cfg.max_retries = _as_int(gateway.get("max_retries", str(cfg.max_retries)), "gateway.max_retries")
    cfg.allowed_fails = _as_int(
        gateway.get("allowed_fails", str(cfg.allowed_fails)), "gateway.allowed_fails"
    )
    cfg.cooldown_time = _as_float(
        gateway.get("cooldown_time", str(cfg.cooldown_time)), "gateway.cooldown_time"
    )
    cfg.routing_strategy = gateway.get("routing_strategy", cfg.routing_strategy).strip()
    cfg.api_key = _expand(gateway.get("api_key", ""))

    # [provider:<name>]
    for section in parser.sections():
        if not section.startswith("provider:"):
            continue
        name = section.split(":", 1)[1].strip()
        if not name:
            raise ConfigError("Empty provider name in section [provider:]")
        cfg.providers[name] = Provider(
            name=name,
            api_base=_expand(parser[section].get("api_base", "")),
            api_key=_expand(parser[section].get("api_key", "")),
            anthropic_base=_expand(parser[section].get("anthropic_base", "")),
        )

    # [anthropic]: Anthropic Messages API passthrough (Claude Code / Anthropic SDK).
    # Claude model names are rewritten to cheap upstream models and are never
    # forwarded to an expensive provider verbatim.
    if parser.has_section("anthropic"):
        section = parser["anthropic"]
        cfg.anthropic.enabled = _as_bool(
            section.get("enabled", "true"), "anthropic.enabled"
        )
        cfg.anthropic.passthrough = _as_bool(
            section.get("passthrough", "false"), "anthropic.passthrough"
        )
        cfg.anthropic.default_provider = section.get(
            "default_provider", cfg.anthropic.default_provider
        ).strip()
        for line in section.get("map", "").splitlines():
            line = line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            alias, sep, raw_targets = line.partition("=")
            alias = alias.strip().lower()
            if not sep or not alias:
                raise ConfigError(
                    f"Invalid [anthropic] map line {line!r}; "
                    f"expected 'alias = provider:model[ | provider:model]'"
                )
            cfg.anthropic.aliases[alias] = _parse_anthropic_targets(
                raw_targets, cfg.providers
            )
        if (
            cfg.anthropic.passthrough
            and cfg.anthropic.default_provider not in cfg.providers
        ):
            raise ConfigError(
                f"anthropic.default_provider '{cfg.anthropic.default_provider}' "
                f"is not a known provider"
            )

    # [model:<group>] with multi-line "deployments"
    for section in parser.sections():
        if not section.startswith("model:"):
            continue
        name = section.split(":", 1)[1].strip()
        raw_deployments = parser[section].get("deployments", "")
        deployments = [
            _parse_deployment(line, cfg.providers)
            for line in raw_deployments.splitlines()
            if line.strip() and not line.strip().startswith(("#", ";"))
        ]
        if not deployments:
            raise ConfigError(f"[{section}] needs at least one deployment")
        cfg.model_groups[name] = deployments

    if not cfg.model_groups:
        raise ConfigError(f"No [model:<name>] sections found in {path}")

    # Expose every deployment under its raw model ID too, so clients can call
    # e.g. "liquid/lfm-3-1.7b:free" directly without an extra alias.
    for deployments in list(cfg.model_groups.values()):
        for dep in deployments:
            cfg.model_groups.setdefault(dep.model, [dep])

    # [fallbacks]: primary_group = target_group, target_group, ...
    if parser.has_section("fallbacks"):
        for primary, raw_targets in parser["fallbacks"].items():
            targets = [t.strip() for t in raw_targets.split(",") if t.strip()]
            if not targets:
                continue
            for target in targets:
                if target not in cfg.model_groups:
                    raise ConfigError(
                        f"Fallback target '{target}' for '{primary}' is not a known model group"
                    )
            if primary not in cfg.model_groups:
                raise ConfigError(f"Fallback source '{primary}' is not a known model group")
            # The router core requires one source key per fallback object.
            cfg.fallbacks.append({primary: targets})

    return cfg


def _model_list(cfg: GatewayConfig) -> list[dict[str, Any]]:
    model_list: list[dict[str, Any]] = []
    for group, deployments in cfg.model_groups.items():
        for dep in deployments:
            provider = cfg.providers[dep.provider]
            # OpenRouter uses its native prefix; every other provider is treated
            # as an OpenAI-compatible endpoint.
            prefix = "openrouter/" if dep.provider == "openrouter" else "openai/"
            params: dict[str, Any] = {
                "model": f"{prefix}{dep.model}",
                "api_key": provider.api_key,
            }
            if provider.api_base:
                params["api_base"] = provider.api_base
            if dep.weight is not None:
                params["weight"] = dep.weight
            model_list.append({"model_name": group, "litellm_params": params})
    return model_list


# ---------------------------------------------------------------------------
# Anthropic Messages passthrough
# ---------------------------------------------------------------------------
def _normalise_model(model: str) -> str:
    return model.strip().lower().removeprefix("anthropic/")


def _is_claude_model(model: str) -> bool:
    return "claude" in _normalise_model(model)


def _resolve_anthropic_targets(
    cfg: GatewayConfig, model: str
) -> list[AnthropicTarget] | None:
    """Return the configured cheap targets for a model name, or None."""
    normalised = _normalise_model(model)
    exact = cfg.anthropic.aliases.get(normalised)
    if exact is not None:
        return exact
    best_key: str | None = None
    for key in cfg.anthropic.aliases:
        if normalised.startswith(key):
            matched = True
        else:
            # Dated/legacy IDs: claude-3-5-sonnet-20241022 has no "claude-sonnet"
            # prefix, so also match by tier ("sonnet", "opus", "haiku").
            tier = key.split("-", 1)[1] if key.startswith("claude-") else ""
            matched = bool(
                tier
                and normalised.startswith("claude")
                and tier in normalised
            )
        if matched and (best_key is None or len(key) > len(best_key)):
            best_key = key
    return cfg.anthropic.aliases[best_key] if best_key else None


def _anthropic_targets_for(cfg: GatewayConfig, model: Any) -> list[AnthropicTarget]:
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(status_code=400, detail="Missing 'model'")

    targets = _resolve_anthropic_targets(cfg, model)
    if targets:
        return targets

    if _is_claude_model(model):
        raise HTTPException(
            status_code=400,
            detail={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        f"Claude model '{model}' has no cheap mapping. "
                        f"Add it under [anthropic] map in gateway.ini."
                    ),
                },
            },
        )

    if not cfg.anthropic.passthrough:
        raise HTTPException(
            status_code=400,
            detail={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        f"Unknown model '{model}'. Enable anthropic.passthrough "
                        f"or add a mapping under [anthropic] map."
                    ),
                },
            },
        )

    provider = cfg.anthropic.default_provider
    if provider not in cfg.providers:
        raise HTTPException(
            status_code=500,
            detail=f"anthropic.default_provider '{provider}' is not configured",
        )
    return [AnthropicTarget(provider=provider, model=model.strip())]


def _anthropic_url(provider: Provider, path: str) -> str:
    base = (provider.anthropic_base or provider.api_base).rstrip("/")
    if not base:
        raise HTTPException(
            status_code=500,
            detail=f"Provider '{provider.name}' has no anthropic_base or api_base",
        )
    return f"{base}{path}" if base.endswith("/v1") else f"{base}/v1{path}"


def _anthropic_timeout(cfg: GatewayConfig, stream: bool) -> dict[str, Any]:
    """Per-request timeout: streams may idle, non-stream requests must not hang."""
    return {
        "connect": 15.0,
        "read": None if stream else cfg.request_timeout,
        "write": 60.0,
        "pool": 15.0,
    }


def _upstream_headers(
    request: Request, provider: Provider, stream: bool
) -> dict[str, str]:
    headers = {
        "content-type": "application/json",
        "accept": "text/event-stream" if stream else "application/json",
        "x-api-key": provider.api_key,
        "anthropic-version": request.headers.get("anthropic-version", "2023-06-01"),
    }
    for name in ("anthropic-beta", "anthropic-dangerous-direct-browser-access"):
        value = request.headers.get(name)
        if value:
            headers[name] = value
    return headers


def _anthropic_response_headers(
    response: httpx.Response, extra: dict[str, str], stream: bool
) -> dict[str, str]:
    headers = dict(extra)
    for name in ("request-id", "retry-after"):
        value = response.headers.get(name)
        if value:
            headers[name] = value
    if stream:
        encoding = response.headers.get("content-encoding")
        if encoding:
            headers["content-encoding"] = encoding
    return headers


async def _relay_anthropic(response: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in response.aiter_raw():
            yield chunk
    finally:
        await response.aclose()


async def _read_anthropic_body(request: Request) -> dict[str, Any]:
    try:
        body = json.loads(await request.body())
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    return body


def _estimate_input_tokens(body: dict[str, Any]) -> int:
    """Rough local token count for /v1/messages/count_tokens fallbacks."""
    parts: list[str] = []
    system = body.get("system")
    if isinstance(system, str):
        parts.append(system)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
                elif block.get("input") is not None:
                    parts.append(json.dumps(block["input"], ensure_ascii=False))
    if body.get("tools"):
        parts.append(json.dumps(body["tools"], ensure_ascii=False))
    text = "\n".join(parts)
    try:
        import tiktoken

        return max(1, len(tiktoken.get_encoding("cl100k_base").encode(text)))
    except Exception:  # noqa: BLE001
        return max(1, (len(text) + 3) // 4)


async def _forward_anthropic(
    request: Request,
    body: dict[str, Any],
    targets: list[AnthropicTarget],
    extra_headers: dict[str, str],
) -> Response:
    """Send an Anthropic Messages request upstream, falling back across targets."""
    cfg: GatewayConfig = request.app.state.config
    client: httpx.AsyncClient = request.app.state.http
    stream = bool(body.get("stream"))
    failures: list[str] = []
    cooldowns: dict[str, float] = getattr(
        request.app.state, "anthropic_cooldowns", {}
    )
    request.app.state.anthropic_cooldowns = cooldowns
    now = time.monotonic()

    # Skip providers that recently failed with a provider-specific error
    # (bad key, key limit, model pool not permitted).  Try them anyway if every
    # target is cooling down, so a cold gateway never refuses a request.
    active = [t for t in targets if cooldowns.get(t.provider, 0.0) <= now]
    attempts = active or targets

    for target in attempts:
        provider = cfg.providers.get(target.provider)
        if provider is None:
            failures.append(f"{target.provider}: unknown provider")
            continue
        payload = {**body, "model": target.model}
        try:
            upstream = client.build_request(
                "POST",
                _anthropic_url(provider, "/messages"),
                headers=_upstream_headers(request, provider, stream),
                params=request.query_params,
                json=payload,
            )
            upstream.extensions["timeout"] = _anthropic_timeout(cfg, stream)
            response = await client.send(upstream, stream=stream)
        except Exception as exc:  # noqa: BLE001
            cooldowns[target.provider] = time.monotonic() + 60.0
            failures.append(
                f"{target.provider}/{target.model}: {type(exc).__name__}: {exc}"
            )
            continue

        # Provider-specific auth/permission and retryable failures: try the next
        # target before any body bytes have reached the client.
        if response.status_code in (401, 403, 408, 429, 500, 502, 503, 504):
            detail = (await response.aread())[:300].decode("utf-8", "replace")
            await response.aclose()
            cooldowns[target.provider] = time.monotonic() + 60.0
            failures.append(
                f"{target.provider}/{target.model}: HTTP {response.status_code} {detail}"
            )
            continue

        cooldowns.pop(target.provider, None)
        content_type = response.headers.get("content-type", "application/json")

        # Non-retryable client error: pass the upstream response through verbatim.
        if response.status_code >= 400:
            content = await response.aread()
            await response.aclose()
            return Response(
                content=content,
                status_code=response.status_code,
                headers={
                    **_anthropic_response_headers(response, extra_headers, False),
                    "content-type": content_type,
                },
            )

        headers = _anthropic_response_headers(response, extra_headers, stream)
        if stream:
            return StreamingResponse(
                _relay_anthropic(response),
                status_code=response.status_code,
                headers={**headers, "content-type": content_type},
            )
        content = response.content
        await response.aclose()
        return Response(
            content=content,
            status_code=response.status_code,
            headers={**headers, "content-type": content_type},
        )

    log.warning("anthropic upstreams failed: %s", "; ".join(failures))
    return JSONResponse(
        status_code=502,
        content={
            "type": "error",
            "error": {
                "type": "api_error",
                "message": "All Anthropic upstreams failed: " + "; ".join(failures),
            },
        },
        headers=extra_headers,
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config(app.state.config_path)
    app.state.config = cfg
    app.state.http = httpx.AsyncClient(
        # Long-lived Anthropic streams: no read timeout, generous write timeout.
        timeout=httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0),
        follow_redirects=False,
    )
    # provider -> monotonic deadline; set after 401/403/5xx and connection errors.
    app.state.anthropic_cooldowns = {}
    app.state.router = Router(
        model_list=_model_list(cfg),
        fallbacks=cfg.fallbacks,
        num_retries=cfg.max_retries,
        timeout=cfg.request_timeout,
        cooldown_time=cfg.cooldown_time,
        allowed_fails=cfg.allowed_fails,
        routing_strategy=cfg.routing_strategy,
        set_verbose=False,
    )
    yield
    await app.state.http.aclose()
    await app.state.router.aclose()


app = FastAPI(title="AI Gateway", version="2.0.0", lifespan=lifespan)
app.state.config_path = os.getenv("GATEWAY_CONFIG", str(DEFAULT_CONFIG))


def _check_auth(
    cfg: GatewayConfig,
    authorization: str | None,
    x_api_key: str | None = None,
) -> None:
    if not cfg.api_key:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        # Anthropic SDK / Claude Code send x-api-key when ANTHROPIC_API_KEY is set.
        token = x_api_key.strip()
    if token != cfg.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    cfg: GatewayConfig = request.app.state.config
    return {
        "status": "ok",
        "models": len(cfg.model_groups),
        "providers": {
            name: bool(provider.api_key) for name, provider in cfg.providers.items()
        },
        "routing_strategy": cfg.routing_strategy,
        "anthropic": {
            "enabled": cfg.anthropic.enabled,
            "passthrough": cfg.anthropic.passthrough,
            "claude_guard": True,
            "aliases": sorted(cfg.anthropic.aliases),
        },
    }


@app.get("/v1/models")
async def list_models(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    cfg: GatewayConfig = request.app.state.config
    _check_auth(cfg, authorization)
    now = int(time.time())
    data = [
        {"id": name, "object": "model", "created": now, "owned_by": "gateway"}
        for name in sorted(cfg.model_groups)
    ]
    return {"object": "list", "data": data}


@app.post("/v1/messages")
async def anthropic_messages(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> Any:
    """Anthropic Messages passthrough for Claude Code / Anthropic SDK clients.

    Claude model names are rewritten to cheap upstream models (see [anthropic]
    map); every other field, header and SSE byte is forwarded untouched.
    """
    cfg: GatewayConfig = request.app.state.config
    _check_auth(cfg, authorization, x_api_key)
    if not cfg.anthropic.enabled:
        raise HTTPException(
            status_code=404, detail="Anthropic Messages endpoint is disabled"
        )

    body = await _read_anthropic_body(request)
    targets = _anthropic_targets_for(cfg, body.get("model"))
    extra = {}
    return await _forward_anthropic(request, body, targets, extra)


@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> Any:
    """Proxy Anthropic token counting, with a local estimate when unsupported."""
    cfg: GatewayConfig = request.app.state.config
    _check_auth(cfg, authorization, x_api_key)
    if not cfg.anthropic.enabled:
        raise HTTPException(
            status_code=404, detail="Anthropic Messages endpoint is disabled"
        )

    body = await _read_anthropic_body(request)
    targets = _anthropic_targets_for(cfg, body.get("model"))
    extra = {}
    client: httpx.AsyncClient = request.app.state.http
    cooldowns: dict[str, float] = getattr(
        request.app.state, "anthropic_cooldowns", {}
    )
    now = time.monotonic()
    active = [t for t in targets if cooldowns.get(t.provider, 0.0) <= now]
    attempts = active or targets

    for target in attempts:
        provider = cfg.providers.get(target.provider)
        if provider is None:
            continue
        try:
            upstream = client.build_request(
                "POST",
                _anthropic_url(provider, "/messages/count_tokens"),
                headers=_upstream_headers(request, provider, False),
                json={**body, "model": target.model},
            )
            upstream.extensions["timeout"] = _anthropic_timeout(cfg, False)
            response = await client.send(upstream)
        except Exception as exc:  # noqa: BLE001
            log.debug("count_tokens failed on %s: %s", target.provider, exc)
            cooldowns[target.provider] = time.monotonic() + 60.0
            continue

        status = response.status_code
        content = response.content
        content_type = response.headers.get("content-type", "application/json")
        headers = _anthropic_response_headers(response, extra, False)
        await response.aclose()
        if status in (401, 403, 404, 408, 429, 500, 502, 503, 504):
            # OpenRouter does not implement Anthropic token counting; other
            # retryable failures are provider-specific too.
            if status != 404:
                cooldowns[target.provider] = time.monotonic() + 60.0
            continue
        return Response(
            content=content,
            status_code=status,
            headers={**headers, "content-type": content_type},
        )

    return JSONResponse(
        {"input_tokens": _estimate_input_tokens(body)},
        headers=extra,
    )


async def _stream(response: Any) -> AsyncIterator[str]:
    try:
        async for chunk in response:
            if hasattr(chunk, "model_dump_json"):
                payload = chunk.model_dump_json(exclude_none=True)
            else:
                payload = json.dumps(chunk, default=str)
            yield f"data: {payload}\n\n"
    except Exception as exc:  # noqa: BLE001
        yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}})}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: str | None = Header(default=None),
) -> Any:
    cfg: GatewayConfig = request.app.state.config
    _check_auth(cfg, authorization)
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    model = body.pop("model", None)
    if not model:
        raise HTTPException(status_code=400, detail="Missing 'model'")
    if model not in cfg.model_groups:
        raise HTTPException(
            status_code=404,
            detail={"message": f"Unknown model '{model}'", "available": sorted(cfg.model_groups)},
        )

    stream = bool(body.pop("stream", False))
    router: Router = request.app.state.router
    headers: dict[str, str] = {}

    try:
        response = await router.acompletion(model=model, stream=stream, **body)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(exc), "type": type(exc).__name__}},
            headers=headers,
        )

    if stream:
        return StreamingResponse(
            _stream(response), media_type="text/event-stream", headers=headers
        )
    return JSONResponse(content=response.model_dump(), headers=headers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAI-compatible proxy gateway")
    parser.add_argument(
        "--config",
        default=os.getenv("GATEWAY_CONFIG", str(DEFAULT_CONFIG)),
        help="Path to gateway.ini (default: ./gateway.ini)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    app.state.config_path = str(args.config)

    import uvicorn

    print(
        f"Gateway listening on http://{config.host}:{config.port} "
        f"({len(config.model_groups)} models, {len(config.fallbacks)} fallback chains)"
    )
    uvicorn.run(app, host=config.host, port=config.port, log_level="warning", workers=1)
