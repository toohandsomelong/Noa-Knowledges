"""Start, warm, and stop Ollama models for the web server."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

import requests

logger = logging.getLogger("kgrag.web.ollama")


def _join_url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def _normalize_model(name: str) -> str:
    if ":" not in name:
        return f"{name}:latest"
    return name


def _parse_host_port(base_url: str) -> tuple[str, int]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    return host, port


def is_reachable(base_url: str, timeout: float = 3.0) -> bool:
    try:
        response = requests.get(_join_url(base_url, "/api/tags"), timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def loaded_model_names(base_url: str, timeout: float = 3.0) -> set[str]:
    try:
        response = requests.get(_join_url(base_url, "/api/ps"), timeout=timeout)
        response.raise_for_status()
        data = response.json()
        names: set[str] = set()
        for model in data.get("models", []):
            for key in ("name", "model"):
                value = model.get(key)
                if isinstance(value, str):
                    names.add(_normalize_model(value))
        return names
    except requests.RequestException:
        return set()


def warm_model(
    base_url: str,
    model: str,
    kind: Literal["chat", "embed"],
    timeout: float = 60.0,
) -> None:
    model = _normalize_model(model)
    if kind == "embed":
        response = requests.post(
            _join_url(base_url, "/api/embed"),
            json={"model": model, "input": ["warmup"], "keep_alive": -1},
            timeout=timeout,
        )
        response.raise_for_status()
        return

    response = requests.post(
        _join_url(base_url, "/api/generate"),
        json={
            "model": model,
            "prompt": "warmup",
            "keep_alive": -1,
            "stream": False,
            "options": {"num_predict": 1},
        },
        timeout=timeout,
    )
    response.raise_for_status()


def unload_model(
    base_url: str,
    model: str,
    kind: Literal["chat", "embed"],
    timeout: float = 30.0,
) -> None:
    model = _normalize_model(model)
    if kind == "embed":
        response = requests.post(
            _join_url(base_url, "/api/embed"),
            json={"model": model, "input": ["warmup"], "keep_alive": 0},
            timeout=timeout,
        )
        response.raise_for_status()
        return

    response = requests.post(
        _join_url(base_url, "/api/generate"),
        json={
            "model": model,
            "prompt": "warmup",
            "keep_alive": 0,
            "stream": False,
            "options": {"num_predict": 1},
        },
        timeout=timeout,
    )
    response.raise_for_status()


def unload_any(base_url: str, model: str, timeout: float = 30.0) -> None:
    last_error: Exception | None = None
    for kind in ("chat", "embed"):
        try:
            unload_model(base_url, model, kind, timeout=timeout)
            return
        except requests.RequestException as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"could not unload model {model} at {base_url}")


def _find_ollama_executable() -> str:
    exe = shutil.which("ollama")
    if exe is None:
        raise RuntimeError("ollama executable not found on PATH")
    return exe


def start_ollama_server(base_url: str) -> subprocess.Popen:
    exe = _find_ollama_executable()
    host, port = _parse_host_port(base_url)
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"{host}:{port}"
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen([exe, "serve"], **kwargs)

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if is_reachable(base_url, timeout=1.0):
            return process
        if process.poll() is not None:
            raise RuntimeError("ollama serve exited before becoming reachable")
        time.sleep(0.5)

    process.terminate()
    raise RuntimeError("ollama serve did not become reachable within 30s")


@dataclass(frozen=True)
class ManagedModel:
    base_url: str
    model: str
    kind: Literal["chat", "embed"]


class OllamaModelManager:
    def __init__(
        self,
        models: list[ManagedModel],
        *,
        startup_timeout: float = 60.0,
        request_timeout: float = 3.0,
    ):
        self.models = models
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._spawned: dict[str, subprocess.Popen] = {}

    def start(self) -> None:
        for model in self.models:
            if not is_reachable(model.base_url, timeout=self.request_timeout):
                if model.base_url not in self._spawned:
                    logger.info("starting ollama serve at %s", model.base_url)
                    self._spawned[model.base_url] = start_ollama_server(model.base_url)
                    logger.info("ollama serve reachable at %s", model.base_url)

        for model in self.models:
            loaded = loaded_model_names(model.base_url, timeout=self.request_timeout)
            normalized = _normalize_model(model.model)
            if normalized in loaded:
                logger.info(
                    "model %s already loaded at %s",
                    model.model,
                    model.base_url,
                )
                continue
            logger.info("warming model %s at %s", model.model, model.base_url)
            warm_model(
                model.base_url,
                model.model,
                model.kind,
                timeout=self.startup_timeout,
            )
            logger.info("model %s warmed at %s", model.model, model.base_url)

    def stop(self) -> None:
        for base_url in self._spawned.keys() | {m.base_url for m in self.models}:
            if not is_reachable(base_url, timeout=self.request_timeout):
                continue
            for name in loaded_model_names(base_url, timeout=self.request_timeout):
                try:
                    logger.info("unloading model %s at %s", name, base_url)
                    unload_any(base_url, name, timeout=self.request_timeout)
                except Exception as exc:
                    logger.error("failed to unload %s at %s: %s", name, base_url, exc)

        for base_url, process in list(self._spawned.items()):
            logger.info("stopping ollama serve at %s", base_url)
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
