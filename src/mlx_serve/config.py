"""
config.py — reads models.yaml and exposes typed configuration.

Config discovery order:
  1. MLX_SERVE_CONFIG env var (explicit override)
  2. ./models.yaml  (current working directory)
  3. ~/.mlx-serve/models.yaml  (user config directory)
  4. Bundled _default_models.yaml inside the package
"""

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _find_config() -> Path:
    """Locate models.yaml using a fallback chain."""
    # 1. Explicit env var
    env_path = os.environ.get("MLX_SERVE_CONFIG")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"MLX_SERVE_CONFIG points to {p} which does not exist")

    # 2. Current working directory
    cwd_path = Path.cwd() / "models.yaml"
    if cwd_path.exists():
        return cwd_path

    # 3. User config directory
    user_path = Path.home() / ".mlx-serve" / "models.yaml"
    if user_path.exists():
        return user_path

    # 4. Bundled default
    bundled = Path(__file__).parent / "_default_models.yaml"
    if bundled.exists():
        return bundled

    raise FileNotFoundError(
        "No models.yaml found. Searched:\n"
        f"  - {cwd_path}\n"
        f"  - {user_path}\n"
        "Run 'mlx-serve init' to generate one."
    )


_CONFIG_PATH = _find_config()


@dataclass
class ModelConfig:
    name: str
    type: str  # "text", "vision", "embedding", "tts", or "stt"
    hf_path: str
    context_length: int = 0  # max output tokens per response (--max-tokens); 0 = server default
    max_kv_cache_size: int = (
        0  # KV cache token capacity for prompt caching (vision: --max-kv-size; ignored for text)
    )
    extra_body: dict = field(
        default_factory=dict
    )  # default request-body params merged into forwarded chat/completions requests (client values win)
    command: list[str] = field(
        default_factory=list
    )  # decision only: external server to spawn instead of laya_mlx; {port} and {hf_path} are filled in
    upstream_model: str = ""  # "model" value sent to that server; defaults to hf_path

    @property
    def uses_subprocess(self) -> bool:
        return self.type in ("text", "vision") or bool(self.command)


@dataclass
class MonitoringConfig:
    log_dir: Path
    metrics_history_size: int = 500
    events_history_size: int = 1000
    memory_sample_interval: int = 10  # seconds, in-memory
    memory_log_interval: int = 60  # seconds, to disk
    log_retention_mb: int = 50  # per JSONL file


_VALID_TYPES = {"text", "vision", "embedding", "tts", "stt", "decision"}


def _load() -> tuple[dict[str, ModelConfig], int, int, int, int, MonitoringConfig]:
    with _CONFIG_PATH.open() as f:
        data = yaml.safe_load(f)

    models = {}
    for entry in data.get("models", []):
        if entry["type"] not in _VALID_TYPES:
            raise ValueError(
                f"Model '{entry['name']}' has invalid type '{entry['type']}'. "
                f"Must be one of: {sorted(_VALID_TYPES)}"
            )
        command = entry.get("command") or []
        if isinstance(command, str):
            command = shlex.split(command)
        if command and entry["type"] != "decision":
            raise ValueError(
                f"Model '{entry['name']}': 'command' is only supported for type 'decision'"
            )
        models[entry["name"]] = ModelConfig(
            name=entry["name"],
            type=entry["type"],
            hf_path=entry["hf_path"],
            context_length=entry.get("context_length", 0),
            max_kv_cache_size=entry.get("max_kv_cache_size", 0),
            extra_body=entry.get("extra_body", {}),
            command=[str(arg) for arg in command],
            upstream_model=entry.get("upstream_model", ""),
        )

    # Monitoring settings (optional section in models.yaml)
    mon_raw = data.get("monitoring", {})
    default_log_dir = Path.home() / ".mlx-serve" / "logs"
    log_dir_str = mon_raw.get("log_dir", str(default_log_dir))
    monitoring = MonitoringConfig(
        log_dir=Path(log_dir_str).expanduser(),
        metrics_history_size=mon_raw.get("metrics_history_size", 500),
        events_history_size=mon_raw.get("events_history_size", 1000),
        memory_sample_interval=mon_raw.get("memory_sample_interval", 10),
        memory_log_interval=mon_raw.get("memory_log_interval", 60),
        log_retention_mb=mon_raw.get("log_retention_mb", 50),
    )

    return (
        models,
        data.get("mlx_port", 8091),
        data.get("manager_port", 8095),
        data.get("inactivity_timeout_seconds", 600),
        data.get("startup_timeout_seconds", 120),
        # Max wait for a first-time model download (HF pull) to finish. Far
        # larger than startup_timeout because multi-GB weights can't arrive in
        # 120s. Only applied when the model is not yet in the HF cache.
        data.get("download_timeout_seconds", 1800),
        # After a model fails to load, reject further requests for it for this
        # many seconds instead of respawning on every retry (prevents the
        # infinite reload loop when a client auto-retries).
        data.get("failure_cooldown_seconds", 30),
        monitoring,
    )


(
    MODELS,
    MLX_PORT,
    MANAGER_PORT,
    INACTIVITY_TIMEOUT,
    STARTUP_TIMEOUT,
    DOWNLOAD_TIMEOUT,
    FAILURE_COOLDOWN,
    MONITORING,
) = _load()

# Optional bearer token auth. Set MLX_API_KEY env var to enable.
# When empty, all requests are accepted (safe for localhost-only deployments).
API_KEY: str = os.environ.get("MLX_API_KEY", "")
