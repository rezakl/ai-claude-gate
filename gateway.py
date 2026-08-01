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
