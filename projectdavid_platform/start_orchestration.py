from __future__ import annotations

import importlib.metadata
import importlib.resources
import json
import logging
import os
import platform as _platform
import re
import secrets
import shutil
import socket as _socket
import subprocess  # nosec B404
import sys
import threading  # nosec B404
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional
from urllib.parse import quote_plus

import typer

from projectdavid_platform.credential_handoff import handoff_admin_credential
from projectdavid_platform.runtime_reconcile import (
    generate_secret,
    reconcile_compose,
    reconcile_env,
)

# ---------------------------------------------------------------------------
# start_orchestration.py
#
# Deployment orchestrator for the Project David / Entities platform.
# Distributed as part of the `projectdavid-platform` pip package.
#
# After `pip install projectdavid-platform`:
#
#   BASE STACK
#   pdavid --mode up                        # Core platform only
#   pdavid --mode up --pull                 # Pull latest images before starting
#   pdavid --mode up --exclude samba        # Start without a specific service
#   pdavid --mode up --services api db      # Start specific services only
#   pdavid --mode logs --follow             # Tail logs
#   pdavid --mode down_only                 # Stop the stack
#
#   GPU INFERENCE via vLLM / Ray Serve (opt-in, requires NVIDIA GPU)
#   pdavid --mode up --vllm                 # vLLM / Ray Serve inference only
#
#   GPU INFERENCE via Ollama (opt-in, requires NVIDIA GPU)
#   pdavid --mode up --ollama               # Ollama local inference
#
#   SOVEREIGN FORGE — Training + Ray inference mesh (opt-in, requires NVIDIA GPU)
#   pdavid --mode up --training             # Full training stack
#
#   MULTI-NODE SCALE-OUT — Adding a second GPU machine to the Ray cluster
#   pdavid worker --join 192.168.1.10
#
#   CONFIGURATION
#   pdavid configure --set HF_TOKEN=hf_abc123
#   pdavid configure --interactive
#   pdavid bootstrap-admin
#
#   CACHE INSPECTION
#   pdavid cache                        # Scan HF cache in inference_worker
#   pdavid cache --node inference_worker_2   # Target a specific worker node
#
#   RAY CLUSTER MANAGEMENT
#   pdavid ray --status                          # Cluster nodes + resource summary
#   pdavid ray --deployments                     # List active Ray Serve deployments
#   pdavid ray --gpu                             # nvidia-smi GPU memory usage
#   pdavid ray --dashboard                       # Print Ray dashboard URL
#   pdavid ray --kill vllm_dep_WwY4...           # Tear down a deployment by name
#   pdavid ray --kill-all                        # Tear down ALL active deployments
#   pdavid ray --status --node inference_worker_2  # Target a specific node
#
#   DATABASE MANAGEMENT
#   pdavid db --status                           # Show active inference deployments
#   pdavid db --nuke-deployments                 # Wipe inference_deployments table
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Container guard
# ---------------------------------------------------------------------------


def _running_in_docker() -> bool:
    return os.getenv("RUNNING_IN_DOCKER") == "1"


if _running_in_docker():
    print(
        "[error] start_orchestration.py cannot be run inside a container.\n"
        "This script manages the Docker Compose stack from the HOST machine only."
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Optional third-party imports
# ---------------------------------------------------------------------------
try:
    import yaml
except ImportError:
    typer.echo("[error] PyYAML is required: pip install PyYAML", err=True)
    raise SystemExit(1)

try:
    from dotenv import dotenv_values, load_dotenv, set_key
except ImportError:
    typer.echo("[error] python-dotenv is required: pip install python-dotenv", err=True)
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# License validator import
# ---------------------------------------------------------------------------
try:
    from projectdavid_platform.license_validator import (
        enforce_license as _enforce_license,
    )

    enforce_license: Callable[[], None] | None = _enforce_license
    _LICENSE_AVAILABLE = True
except ImportError:
    enforce_license = None
    _LICENSE_AVAILABLE = False

# Q ships a deliberately frozen, first-party Project David runtime. The
# standalone Q entrypoint opts into this private mode before invoking the CLI.
# Normal projectdavid-platform installations must never enable it.
_FIRST_PARTY_EMBEDDED_RUNTIME = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
log = logging.getLogger(__name__)


def _enable_first_party_embedded_runtime() -> None:
    """Enable the private licence exemption used only by the Q-frozen runtime."""
    global _FIRST_PARTY_EMBEDDED_RUNTIME
    _FIRST_PARTY_EMBEDDED_RUNTIME = True


def _enforce_runtime_license() -> bool:
    """
    Enforce the commercial Platform licence unless this is the first-party
    embedded Q runtime.

    Ordinary Platform installations fail closed if the validator itself is
    unavailable. Q's special frozen executable deliberately excludes the
    validator and opts into the embedded-runtime exemption from its entrypoint.
    """
    if _FIRST_PARTY_EMBEDDED_RUNTIME:
        log.debug(
            "Commercial licence enforcement disabled for first-party embedded runtime."
        )
        return True

    if not _LICENSE_AVAILABLE or enforce_license is None:
        log.error("Project David licence validator is unavailable; refusing startup.")
        return False

    enforce_license()
    return True


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_DB_CONTAINER_PORT = "3306"
DEFAULT_DB_SERVICE_NAME = "db"
API_SERVICE_NAME = "api"
API_CONTAINER_NAME = "fastapi_cosmic_catalyst"
BASE_COMPOSE_FILE = "docker-compose.yml"
OLLAMA_COMPOSE_FILE = "docker-compose.ollama.yml"
PACKAGE_NAME = "projectdavid_platform"
CHANGELOG_URL = "https://github.com/project-david-ai/platform/blob/master/CHANGELOG.md"

INFERENCE_WORKER_CONTAINER = "inference_worker"
DB_CONTAINER_NAME = "my_mysql_cosmic_catalyst"

_BUNDLED_CONFIGS = [
    ("docker-compose.yml", "docker-compose.yml"),
    ("docker-compose.ollama.yml", "docker-compose.ollama.yml"),
    ("docker/nginx/nginx.conf", "docker/nginx/nginx.conf"),
    ("docker/otel/otel-config.yaml", "docker/otel/otel-config.yaml"),
    ("docker/searxng/settings.yml", "docker/searxng/settings.yml"),
]

_DOCKER_INSTALL_URLS = {
    "windows": "https://docs.docker.com/desktop/install/windows-install/",
    "darwin": "https://docs.docker.com/desktop/install/mac-install/",
    "linux": "https://docs.docker.com/engine/install/",
}
_DOCKER_COMPOSE_INSTALL_URL = "https://docs.docker.com/compose/install/"
_NVIDIA_TOOLKIT_INSTALL_URL = "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"

# ---------------------------------------------------------------------------
# Compose file path resolution
# ---------------------------------------------------------------------------


def _resolve_compose_file(filename: str) -> str:
    local = Path.cwd() / filename
    if local.exists():
        log.debug("Using local compose file: %s", local)
        return str(local)
    try:
        pkg_files = importlib.resources.files(PACKAGE_NAME)
        resource = pkg_files / filename
        with importlib.resources.as_file(resource) as p:
            resolved = str(p)
        log.debug("Using bundled compose file: %s", resolved)
        return resolved
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        log.warning(
            "Compose file '%s' not found locally or in installed package. "
            "Try reinstalling: pip install --force-reinstall projectdavid-platform",
            filename,
        )
        return filename


# ---------------------------------------------------------------------------
# Typer app
# ---------------------------------------------------------------------------
_TYPER_HELP = (
    "Deployment orchestrator for the Project David / Entities platform.\n\n"
    "Install:    pip install projectdavid-platform\n\n"
    "Base stack: pdavid --mode up\n"
    "Update:     pdavid --mode up --pull\n\n"
    "vLLM / Ray Serve inference (opt-in):\n"
    "  pdavid --mode up --vllm\n\n"
    "Ollama inference (opt-in):\n"
    "  pdavid --mode up --ollama\n\n"
    "Sovereign Forge — training + Ray inference mesh (opt-in):\n"
    "  pdavid --mode up --training\n\n"
    "Scale-out — add a second GPU node to the cluster:\n"
    "  pdavid worker --join <head-node-ip>\n\n"
    "Config:     pdavid configure --set HF_TOKEN=hf_abc123\n"
    "Admin:      pdavid bootstrap-admin"
)

app = typer.Typer(
    name="pdavid",
    help=_TYPER_HELP,
    add_completion=False,
)


def _activate_runtime_directory(
    runtime_dir: Optional[Path],
    *,
    managed_runtime: bool = False,
) -> Path:
    """
    Activate the Project David runtime instance for this CLI process.

    The launcher location and runtime instance are deliberately separate.
    All mutable runtime state (.env, compose files, shared_data, bootstrap
    state) belongs to the runtime directory, not to the installed launcher.

    Resolution order:
      1. --runtime-dir
      2. PDAVID_RUNTIME_HOME
      3. current working directory (backwards compatible)
    """
    configured = runtime_dir

    if configured is None:
        environment_value = os.environ.get("PDAVID_RUNTIME_HOME", "").strip()
        if environment_value:
            configured = Path(environment_value)

    if configured is None:
        resolved = Path.cwd().resolve()
    else:
        resolved = Path(configured).expanduser().resolve()

    if not resolved.exists():
        if managed_runtime:
            resolved.mkdir(
                parents=True,
                exist_ok=True,
            )
            log.info(
                "Created managed Project David runtime directory: %s",
                resolved,
            )
        else:
            raise typer.BadParameter(
                f"Project David runtime directory does not exist: {resolved}",
                param_hint="--runtime-dir",
            )

    if not resolved.is_dir():
        raise typer.BadParameter(
            f"Project David runtime path is not a directory: {resolved}",
            param_hint="--runtime-dir",
        )

    os.chdir(resolved)
    log.debug("Project David runtime directory: %s", resolved)

    return resolved


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
class Orchestrator:

    _ENV_FILE = ".env"
    _ENV_EXAMPLE_FILE = ".env.example"

    _GENERATED_SECRETS = [
        "SIGNED_URL_SECRET",
        "API_KEY",
        "MYSQL_ROOT_PASSWORD",
        "MYSQL_PASSWORD",
        "SECRET_KEY",
        "DEFAULT_SECRET_KEY",
        "SANDBOX_AUTH_SECRET",
        "PROJECT_DAVID_CREDENTIAL_KEY",
        "PROJECT_DAVID_PROVIDER_KEY_HMAC_KEY",
        "SMBCLIENT_PASSWORD",
        "SEARXNG_SECRET_KEY",
        "INGESTION_QUERY_TOKEN",
    ]

    _GENERATED_TOOL_IDS = [
        "TOOL_CODE_INTERPRETER",
        "TOOL_WEB_SEARCH",
        "TOOL_COMPUTER",
        "TOOL_VECTOR_STORE_SEARCH",
    ]

    _USER_REQUIRED = {
        "HF_TOKEN": (
            "HF_TOKEN",
            (
                "HuggingFace personal access token.\n"
                "  Required for downloading gated models and pushing fine-tuned adapters.\n"
                "  Get one at: https://huggingface.co/settings/tokens"
            ),
            True,
        ),
    }

    _DANGEROUS_ROTATION = {
        "MYSQL_PASSWORD",
        "MYSQL_ROOT_PASSWORD",
        "SMBCLIENT_PASSWORD",
    }

    _REQUIRES_DOWN = {
        "SECRET_KEY",
        "DEFAULT_SECRET_KEY",
        "SIGNED_URL_SECRET",
        "SANDBOX_AUTH_SECRET",
        "SEARXNG_SECRET_KEY",
        "ADMIN_API_KEY",
        "INGESTION_QUERY_TOKEN",
    }

    _INSECURE_VALUES = {
        "default",
        "your_secret_key_here",
        "changeme",
        "changeme_use_a_real_secret",
        "change_me_root",
        "change_me_password",
        "change_me_secret_key",
        "",
    }

    _DEFAULT_VALUES = {
        "NODE_ID": f"node_{_socket.gethostname()}",
        "RAY_ADDRESS": "",
        "RAY_DASHBOARD_PORT": "8265",
        "RAY_CLIENT_SERVER_PORT": "10001",
        "TRAINING_PROFILE": "laptop",
        "VLLM_BASE_URL": "http://inference_worker:8000",
        "OLLAMA_BASE_URL": "http://ollama:11434/v1",
        "ASSISTANTS_BASE_URL": "http: // nginx_proxy: 80",
        "SANDBOX_SERVER_URL": "http://sandbox:8000",
        "DOWNLOAD_BASE_URL": "http://localhost:80/v1/files/download",
        "HF_TOKEN": "",  # nosec B105
        "HF_CACHE_PATH": "",
        "BASE_URL_HEALTH": "http://localhost:80/v1/health",
        "SHELL_SERVER_URL": "ws://sandbox:8000/ws/computer",
        "SHELL_SERVER_EXTERNAL_URL": "ws://localhost:8000/ws/computer",
        "CODE_EXECUTION_URL": "ws://sandbox:8000/ws/execute",
        "DISABLE_FIREJAIL": "true",
        "WEB_FAVICONS_ENABLED": "true",
        "INGESTION_CPU_THREADS": "4",
        "SHARED_PATH": "./shared_data",
        "AUTO_MIGRATE": "1",
        "MYSQL_HOST": DEFAULT_DB_SERVICE_NAME,
        "MYSQL_PORT": DEFAULT_DB_CONTAINER_PORT,
        "MYSQL_DATABASE": "entities_db",
        "MYSQL_USER": "api_user",
        "REDIS_URL": "redis://redis:6379/0",
        "ADMIN_USER_EMAIL": "admin@example.com",
        "ADMIN_USER_ID": "",
        "ADMIN_KEY_PREFIX": "",
        "SMBCLIENT_SERVER": "samba_server",
        "SMBCLIENT_SHARE": "cosmic_share",
        "SMBCLIENT_USERNAME": "samba_user",
        "SMBCLIENT_PORT": "445",
        "SAMBA_USERID": "1000",
        "SAMBA_GROUPID": "1000",
        "HYPERBOLIC_BASE_URL": "https://api.hyperbolic.ai/inference/v1",
        "TOGETHER_BASE_URL": "https://api.together.xyz/v1",
        "LOG_LEVEL": "INFO",
        "PYTHONUNBUFFERED": "1",
    }

    # Explicit, audited default migrations for existing generated runtimes.
    # Only a value matching a known obsolete packaged default is updated;
    # customized endpoints and all generated credentials are preserved.
    # Extend this mapping when future provider defaults change.
    _ENV_DEFAULT_MIGRATIONS = {
        "HYPERBOLIC_BASE_URL": {
            "https://api.hyperbolic.xyz/v1": "https://api.hyperbolic.ai/inference/v1",
        },
    }

    _ENV_STRUCTURE = {
        "Node Identity": ["NODE_ID"],
        "Base URLs": ["ASSISTANTS_BASE_URL", "SANDBOX_SERVER_URL", "DOWNLOAD_BASE_URL"],
        "Inference": ["VLLM_BASE_URL", "OLLAMA_BASE_URL"],
        "Inference Providers": ["HYPERBOLIC_BASE_URL", "TOGETHER_BASE_URL"],
        "AI Model Configuration": ["HF_TOKEN", "HF_CACHE_PATH"],
        "Sovereign Forge": [
            "RAY_ADDRESS",
            "RAY_DASHBOARD_PORT",
            "RAY_CLIENT_SERVER_PORT",
            "TRAINING_PROFILE",
        ],
        "Database Configuration": [
            "DATABASE_URL",
            "SPECIAL_DB_URL",
            "MYSQL_ROOT_PASSWORD",
            "MYSQL_DATABASE",
            "MYSQL_USER",
            "MYSQL_PASSWORD",
            "MYSQL_HOST",
            "MYSQL_PORT",
            "REDIS_URL",
        ],
        "API Keys & Secrets": [
            "API_KEY",
            "ADMIN_API_KEY",
            "SIGNED_URL_SECRET",
            "SANDBOX_AUTH_SECRET",
            "PROJECT_DAVID_CREDENTIAL_KEY",
            "PROJECT_DAVID_PROVIDER_KEY_HMAC_KEY",
            "SECRET_KEY",
            "DEFAULT_SECRET_KEY",
            "SEARXNG_SECRET_KEY",
        ],
        "Platform Settings": [
            "BASE_URL_HEALTH",
            "SHELL_SERVER_URL",
            "SHELL_SERVER_EXTERNAL_URL",
            "CODE_EXECUTION_URL",
            "DISABLE_FIREJAIL",
            "SHARED_PATH",
            "AUTO_MIGRATE",
            "WEB_FAVICONS_ENABLED",
        ],
        "Admin Configuration": [
            "ADMIN_USER_EMAIL",
            "ADMIN_USER_ID",
            "ADMIN_KEY_PREFIX",
        ],
        "SMB Client Configuration": [
            "SMBCLIENT_SERVER",
            "SMBCLIENT_SHARE",
            "SMBCLIENT_USERNAME",
            "SMBCLIENT_PASSWORD",
            "SMBCLIENT_PORT",
        ],
        "Samba Server Configuration": ["SAMBA_USERID", "SAMBA_GROUPID"],
        "Tool Identifiers": [
            "TOOL_CODE_INTERPRETER",
            "TOOL_WEB_SEARCH",
            "TOOL_COMPUTER",
            "TOOL_VECTOR_STORE_SEARCH",
        ],
        "Native Vector Ingestion": ["INGESTION_QUERY_TOKEN", "INGESTION_CPU_THREADS"],
        "Other": ["PDAVID_VERSION", "LOG_LEVEL", "PYTHONUNBUFFERED"],
    }

    _SUMMARY_KEYS = [
        "API_KEY",
        "ADMIN_API_KEY",
        "DATABASE_URL",
        "SPECIAL_DB_URL",
        "SHARED_PATH",
    ]

    def __init__(self, args: SimpleNamespace) -> None:
        self.args = args
        self.is_windows = _platform.system() == "Windows"
        self.log = log
        self.progress_json = bool(getattr(args, "progress_json", False))
        self.managed_runtime = bool(getattr(args, "managed_runtime", False))

        if getattr(self.args, "verbose", False):
            self.log.setLevel(logging.DEBUG)

        self._ensure_config_files()
        self._reconcile_compose_defaults()

        self.base_compose = _resolve_compose_file(BASE_COMPOSE_FILE)
        self.ollama_compose = _resolve_compose_file(OLLAMA_COMPOSE_FILE)

        self.compose_config = self._load_compose_config()
        self._check_for_required_env_file()
        self._configure_shared_path()
        self._configure_hf_cache_path()
        self._ensure_node_id()

        if getattr(self.args, "training", False):
            self._merge_env_for_training()

        self._ensure_dockerignore()

    @property
    def _env_file_abs(self) -> str:
        return str(Path(self._ENV_FILE).resolve())

    def _check_version_upgrade(self) -> None:
        try:
            installed = importlib.metadata.version("projectdavid-platform")
        except importlib.metadata.PackageNotFoundError:
            return

        env_version = os.environ.get("PDAVID_VERSION", "").strip()

        if not env_version:
            self._write_pdavid_version(installed)
            return

        if env_version == installed:
            return

        typer.echo("\n" + "=" * 60)
        typer.echo("  Platform update detected")
        typer.echo("=" * 60)
        typer.echo(f"  Installed : {installed}")
        typer.echo(f"  Running   : {env_version}")
        typer.echo(
            "\n  New features and fixes are available.\n"
            f"  What's new: {CHANGELOG_URL}\n\n"
            "  To apply the update and pull the latest container images:\n\n"
            "    pdavid --mode up --pull\n\n"
            "  Your data and secrets are not affected.\n"
        )
        typer.echo("=" * 60 + "\n")
        self._write_pdavid_version(installed)

    def _write_pdavid_version(self, version: str) -> None:
        try:
            env_path = Path(self._ENV_FILE)
            if not env_path.exists():
                return
            set_key(str(env_path), "PDAVID_VERSION", version)
            os.environ["PDAVID_VERSION"] = version
        except Exception as e:
            self.log.debug("Could not update PDAVID_VERSION in .env: %s", e)

    def _reconcile_compose_defaults(self) -> None:
        """Layer new packaged Compose definitions above user-owned configuration."""
        bundled = importlib.resources.files(PACKAGE_NAME)
        for filename, attribute, overlay_name in (
            (
                BASE_COMPOSE_FILE,
                "_reconciled_compose_overlay",
                ".projectdavid-reconciled.yml",
            ),
            (
                OLLAMA_COMPOSE_FILE,
                "_reconciled_ollama_compose_overlay",
                ".projectdavid-reconciled.ollama.yml",
            ),
        ):
            overlay = Path.cwd() / overlay_name
            setattr(
                self,
                attribute,
                (
                    overlay
                    if reconcile_compose(
                        packaged_compose=(bundled / filename).read_text(
                            encoding="utf-8"
                        ),
                        local_compose=Path.cwd() / filename,
                        overlay_path=overlay,
                    )
                    else None
                ),
            )

    def _ensure_config_files(self) -> None:
        copied = []

        for pkg_rel, cwd_rel in _BUNDLED_CONFIGS:
            dest = Path.cwd() / cwd_rel

            if dest.exists():
                if dest.is_dir():
                    raise RuntimeError(
                        f"Expected configuration file at {dest}, found directory. "
                        "Refusing to remove existing runtime data."
                    )
                if not self.managed_runtime:
                    self.log.debug("Existing runtime config preserved: %s", cwd_rel)
                    continue

            try:
                pkg_files = importlib.resources.files(PACKAGE_NAME)
                resource = pkg_files
                for part in pkg_rel.split("/"):
                    resource = resource / part

                with importlib.resources.as_file(resource) as src:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    copied.append(cwd_rel)
                    self.log.info("Installed config: %s", cwd_rel)

            except Exception as e:
                self.log.warning(
                    "Could not install bundled config '%s': %s. "
                    "Reinstall with: pip install --force-reinstall projectdavid-platform",
                    cwd_rel,
                    e,
                )

        if copied and not self.managed_runtime:
            typer.echo(
                f"\n  Installed {len(copied)} file(s) to CWD:\n"
                + "\n".join(f"    {f}" for f in copied)
                + "\n  Edit them freely — pdavid will never overwrite local copies.\n"
            )

    def _has_docker(self) -> bool:
        if shutil.which("docker"):
            return True
        system = _platform.system().lower()
        install_url = _DOCKER_INSTALL_URLS.get(
            system, "https://docs.docker.com/get-docker/"
        )
        self._emit_error(
            "DOCKER_UNAVAILABLE",
            "Docker is not available.",
        )
        typer.echo(
            f"\nDocker is not installed or not found in PATH.\n"
            f"Install Docker for your platform: {install_url}\n"
            "Once installed, re-run: pdavid --mode up\n",
            err=True,
        )
        return False

    def _has_docker_compose(self) -> bool:
        try:
            self._run_command(
                ["docker", "compose", "version"],
                check=True,
                capture_output=True,
                suppress_logs=True,
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            self._emit_error(
                "DOCKER_COMPOSE_UNAVAILABLE",
                "Docker Compose is not available.",
            )
            typer.echo(
                f"\nThe Docker Compose plugin is not available.\n"
                f"Install it: {_DOCKER_COMPOSE_INSTALL_URL}\n"
                "Once installed, re-run: pdavid --mode up\n",
                err=True,
            )
            return False

    def _has_nvidia_support(self) -> bool:
        cmd = shutil.which("nvidia-smi")
        if not cmd:
            return False
        try:
            self._run_command(
                [cmd], check=True, capture_output=True, suppress_logs=True
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _validate_gpu_prereqs(self, flag: str) -> bool:
        if self._has_nvidia_support():
            self.log.info("NVIDIA GPU support confirmed.")
            return True
        self._emit_error(
            "GPU_UNAVAILABLE",
            "A compatible NVIDIA GPU is required.",
        )
        typer.echo(
            f"\nGPU service requested ({flag}) but NVIDIA drivers / nvidia-smi not found.\n"
            "Requirements:\n"
            "  1. NVIDIA GPU with drivers installed\n"
            f"  2. NVIDIA Container Toolkit: {_NVIDIA_TOOLKIT_INSTALL_URL}\n"
            "\nTo start without GPU services, omit the GPU flags:\n"
            "  pdavid --mode up\n",
            err=True,
        )
        return False

    def _preflight(self) -> bool:
        self.log.debug("Running preflight dependency checks...")

        if not _enforce_runtime_license():
            self._emit_error(
                "LICENSE_INVALID",
                "Project David runtime validation failed.",
            )
            return False

        if not self._has_docker():
            return False
        if not self._has_docker_compose():
            return False

        training = getattr(self.args, "training", False)
        vllm = getattr(self.args, "vllm", False)
        ollama = getattr(self.args, "ollama", False)

        if training and not self._validate_gpu_prereqs("--training"):
            return False

        if vllm and not self._validate_gpu_prereqs("--vllm"):
            return False

        if training or vllm:
            ray_ports = {
                8265: ("Ray dashboard", "error"),
                10001: ("Ray client server", "error"),
                8002: ("inference-worker HTTP (Ray Serve)", "warn"),
            }
            if training:
                ray_ports[9001] = ("training-api", "error")

            if not self._check_port_conflicts(ray_ports):
                return False

        if ollama and not self._validate_gpu_prereqs("--ollama"):
            return False

        self.log.debug("Preflight checks passed.")
        return True

    def _compose_files(self) -> list:
        files = [
            "--project-directory",
            str(Path.cwd()),
            "--env-file",
            self._env_file_abs,
            "-f",
            self.base_compose,
        ]

        base_overlay = getattr(self, "_reconciled_compose_overlay", None)
        if base_overlay is not None:
            files += ["-f", str(base_overlay)]

        if getattr(self.args, "ollama", False):
            files += ["-f", self.ollama_compose]
            ollama_overlay = getattr(self, "_reconciled_ollama_compose_overlay", None)
            if ollama_overlay is not None:
                files += ["-f", str(ollama_overlay)]

        release_override = getattr(
            self.args,
            "release_override",
            None,
        )

        if release_override:
            files += [
                "-f",
                str(release_override),
            ]

        if getattr(self.args, "vllm", False):
            files += ["--profile", "vllm"]

        if getattr(self.args, "training", False):
            files += ["--profile", "training"]

        return files

    def _emit_progress(
        self,
        stage: str,
        **details: object,
    ) -> None:
        if not self.progress_json:
            return

        payload: dict[str, object] = {
            "type": "progress",
            "stage": stage,
        }

        payload.update(
            {key: value for key, value in details.items() if value is not None}
        )

        typer.echo(
            "Q_PROGRESS "
            + json.dumps(
                payload,
                separators=(",", ":"),
            )
        )

    def _emit_error(self, code: str, message: str) -> None:
        if not self.progress_json:
            return

        typer.echo(
            "Q_ERROR "
            + json.dumps(
                {
                    "type": "error",
                    "code": code,
                    "message": message,
                },
                separators=(",", ":"),
            ),
            err=True,
        )

    def _get_required_images(self) -> List[str]:
        result = self._run_command(
            ["docker", "compose"] + self._compose_files() + ["config", "--images"],
            check=True,
            capture_output=True,
            suppress_logs=True,
        )

        return sorted(
            {
                line.strip()
                for line in (result.stdout or "").splitlines()
                if line.strip()
            }
        )

    def _get_missing_images(self, images: List[str]) -> List[str]:
        missing = []
        total = len(images)

        if total:
            self._emit_progress(
                "images_checking",
                current=0,
                total=total,
            )

        for index, image in enumerate(
            images,
            start=1,
        ):
            result = self._run_command(
                ["docker", "image", "inspect", image],
                check=False,
                capture_output=True,
                suppress_logs=True,
            )

            if result.returncode != 0:
                missing.append(image)

            self._emit_progress(
                "images_checking",
                current=index,
                total=total,
                item=image,
            )

        return missing

    def _prepare_required_images(self) -> None:
        if getattr(
            self.args,
            "release_override",
            None,
        ):
            # Q has already inspected, pulled, and verified every
            # planner-requested immutable digest before invoking Platform.
            return

        if not self.progress_json:
            return

        self._emit_progress("images_checking")

        images = self._get_required_images()
        missing = self._get_missing_images(images)

        if not missing:
            return

        self._emit_progress(
            "image_missing",
            total=len(missing),
        )

        total = len(missing)

        for index, image in enumerate(
            missing,
            start=1,
        ):
            self._emit_progress(
                "image_downloading",
                current=index - 1,
                total=total,
                item=image,
            )

            self._run_command(
                ["docker", "pull", image],
                check=True,
            )

            self._emit_progress(
                "image_downloading",
                current=index,
                total=total,
                item=image,
            )

    def _get_all_services(self) -> List[str]:
        if not self.compose_config:
            return []
        names = list(self.compose_config.get("services", {}).keys())
        overlay = getattr(self, "_reconciled_compose_overlay", None)
        if overlay is not None:
            additions = yaml.safe_load(overlay.read_text(encoding="utf-8")) or {}
            names.extend(additions.get("services", {}).keys())
        return list(dict.fromkeys(names))

    def _get_active_services(
        self,
        target: List[str],
    ) -> List[str]:
        if target:
            return list(dict.fromkeys(target))

        try:
            result = self._run_command(
                ["docker", "compose"]
                + self._compose_files()
                + [
                    "config",
                    "--services",
                ],
                check=True,
                capture_output=True,
                suppress_logs=True,
            )
        except Exception:
            # Progress discovery must never make
            # stack startup fail.
            return []

        if result is None:
            return []

        stdout = (
            getattr(
                result,
                "stdout",
                "",
            )
            or ""
        )

        return list(
            dict.fromkeys(line.strip() for line in stdout.splitlines() if line.strip())
        )

    def _get_running_services(self) -> List[str]:
        result = self._run_command(
            ["docker", "compose"]
            + self._compose_files()
            + [
                "ps",
                "--status",
                "running",
                "--services",
            ],
            check=False,
            capture_output=True,
            suppress_logs=True,
        )

        if result.returncode != 0:
            return []

        return [
            line.strip() for line in (result.stdout or "").splitlines() if line.strip()
        ]

    def _emit_service_start_progress(
        self,
        services: List[str],
        previous_running=None,
    ):
        service_set = set(services)

        running = [
            service
            for service in self._get_running_services()
            if service in service_set
        ]

        running_set = set(running)

        previous = set(previous_running) if previous_running else set()

        newly_running = [service for service in running if service not in previous]

        self._emit_progress(
            "containers_starting",
            current=len(running_set),
            total=len(services),
            item=(newly_running[-1] if newly_running else None),
        )

        return running_set

    def _run_compose_up_with_progress(
        self,
        up_cmd,
        target: List[str],
    ):
        if not getattr(
            self,
            "progress_json",
            False,
        ):
            self._emit_progress(
                "containers_starting",
            )

            return self._run_command(
                up_cmd,
                check=True,
            )

        services = self._get_active_services(
            target,
        )

        if not services:
            self._emit_progress(
                "containers_starting",
            )

            return self._run_command(
                up_cmd,
                check=True,
            )

        self._emit_progress(
            "containers_starting",
            current=0,
            total=len(services),
        )

        stop_event = threading.Event()

        previous_running: set[str] = set()

        def monitor():
            nonlocal previous_running

            while not stop_event.is_set():
                try:
                    running = set(
                        service
                        for service in self._get_running_services()
                        if service in set(services)
                    )

                    if running != previous_running:
                        newly_running = [
                            service
                            for service in services
                            if (service in running and service not in previous_running)
                        ]

                        self._emit_progress(
                            "containers_starting",
                            current=len(running),
                            total=len(services),
                            item=(newly_running[-1] if newly_running else None),
                        )

                        previous_running = running

                except Exception as exc:
                    # Progress telemetry must never
                    # make stack startup fail.
                    self.log.debug(
                        "Service progress inspection failed: %s",
                        exc,
                    )

                stop_event.wait(
                    0.35,
                )

        monitor_thread = threading.Thread(
            target=monitor,
            name="pdavid-q-progress",
            daemon=True,
        )

        monitor_thread.start()

        try:
            result = self._run_command(
                up_cmd,
                check=True,
            )
        finally:
            stop_event.set()

            monitor_thread.join(
                timeout=2,
            )

        try:
            final_running = set(
                service
                for service in self._get_running_services()
                if service in set(services)
            )

            if final_running != previous_running:
                newly_running = [
                    service
                    for service in services
                    if (service in final_running and service not in previous_running)
                ]

                self._emit_progress(
                    "containers_starting",
                    current=len(
                        final_running,
                    ),
                    total=len(services),
                    item=(newly_running[-1] if newly_running else None),
                )

        except Exception as exc:
            # Startup already succeeded; a telemetry
            # inspection failure is non-fatal.
            self.log.debug(
                "Final service progress inspection failed: %s",
                exc,
            )

        return result

    def _run_command(
        self,
        cmd_list,
        check=True,
        capture_output=False,
        text=True,
        suppress_logs=False,
        **kwargs,
    ):
        if not suppress_logs:
            self.log.info("Running: %s", " ".join(str(c) for c in cmd_list))
        try:
            result = subprocess.run(  # nosec B602 B603 B607
                cmd_list,
                check=check,
                capture_output=capture_output,
                text=text,
                shell=self.is_windows,
                **kwargs,
            )
            return result
        except subprocess.CalledProcessError as e:
            self.log.error(
                "Command failed (code %s): %s",
                e.returncode,
                " ".join(str(c) for c in cmd_list),
            )
            if e.stdout:
                self.log.error("STDOUT:\n%s", e.stdout.strip())
            if e.stderr:
                self.log.error("STDERR:\n%s", e.stderr.strip())
            if check:
                raise
            return e
        except Exception as e:
            self.log.error("Error running command: %s", e)
            raise

    def _ensure_dockerignore(self):
        di = Path(".dockerignore")
        if not di.exists():
            di.write_text(
                "__pycache__/\n.venv/\nnode_modules/\n*.log\n*.pyc\n.git/\n"
                ".env*\n.env\n*.sqlite\ndist/\nbuild/\ncoverage/\ntmp/\n*.egg-info/\n"
                ".pdavid.lic\n"
            )

    def _load_compose_config(self):
        p = Path(self.base_compose)
        if not p.is_file():
            return None
        try:
            return yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as e:
            self.log.error("Error parsing %s: %s", self.base_compose, e)
            return None

    def _get_host_port_from_compose_service(self, service_name, container_port):
        if not self.compose_config:
            return None
        try:
            ports = (
                self.compose_config.get("services", {})
                .get(service_name, {})
                .get("ports", [])
            )
            container_port_base = str(container_port).split("/")[0]
            for mapping in ports:
                parts = str(mapping).split(":")
                if len(parts) == 2:
                    host_p, cont_p = parts
                elif len(parts) == 3:
                    host_p, cont_p = parts[1], parts[2]
                else:
                    continue
                if cont_p.split("/")[0] == container_port_base:
                    return host_p.strip()
        except Exception as e:
            self.log.error("Error parsing ports for %s: %s", service_name, e)
        return None

    def _ensure_node_id(self) -> None:
        env_path = Path(self._ENV_FILE)
        if not env_path.exists():
            return
        content = env_path.read_text(encoding="utf-8")
        if re.search(r"^NODE_ID=", content, re.MULTILINE):
            return
        node_id = f"node_{_socket.gethostname()}"
        content += f"\n# Auto-generated node identity\nNODE_ID={node_id}\n"
        env_path.write_text(content, encoding="utf-8")
        os.environ["NODE_ID"] = node_id
        self.log.info("NODE_ID set to: %s", node_id)

    def _prompt_user_required(self, env_values: dict, generation_log: dict):
        inherited = {}
        needs_prompt = {}
        for key, meta in self._USER_REQUIRED.items():
            shell_value = os.environ.get(key, "").strip()
            if shell_value:
                inherited[key] = shell_value
                env_values[key] = shell_value
                generation_log[key] = "Inherited from shell environment"
                self.log.info("'%s' already set in environment — skipping prompt.", key)
            else:
                needs_prompt[key] = meta

        if inherited:
            typer.echo(f"\n  Inherited from environment: {', '.join(inherited.keys())}")

        if not needs_prompt:
            return

        if not sys.stdin.isatty():
            self.log.warning(
                "Non-interactive environment. User-required variables left blank: %s. "
                "Set them with: pdavid configure --set KEY=VALUE",
                ", ".join(needs_prompt.keys()),
            )
            return

        typer.echo("\n" + "=" * 60)
        typer.echo("  Optional: User-Supplied Configuration")
        typer.echo("=" * 60)
        for key, (label, help_text, hide) in needs_prompt.items():
            typer.echo(f"  {help_text}\n")
            value = typer.prompt(
                f"  {label} (press Enter to skip)",
                default="",
                show_default=False,
                hide_input=hide,
            )
            if value.strip():
                env_values[key] = value.strip()
                generation_log[key] = "Provided interactively by user"
                typer.echo(f"  {key} saved.\n")
            else:
                self.log.warning(
                    "'%s' skipped. Run: pdavid configure --set %s=<value>", key, key
                )
        typer.echo("=" * 60 + "\n")

    def _generate_dot_env_file(self):
        self.log.info("Generating '%s'...", self._ENV_FILE)
        env_values = dict(self._DEFAULT_VALUES)
        generation_log = {k: "Default value" for k in env_values}

        for key in self._GENERATED_SECRETS:
            env_values[key] = generate_secret(key)
            generation_log[key] = "Generated new secret (forced)"

        for key in self._GENERATED_TOOL_IDS:
            env_values[key] = f"tool_{secrets.token_hex(10)}"
            generation_log[key] = "Generated new tool ID"

        db_user = env_values.get("MYSQL_USER")
        db_pass = env_values.get("MYSQL_PASSWORD")
        db_host = env_values.get("MYSQL_HOST", DEFAULT_DB_SERVICE_NAME)
        db_port = env_values.get("MYSQL_PORT", DEFAULT_DB_CONTAINER_PORT)
        db_name = env_values.get("MYSQL_DATABASE")
        if all([db_user, db_pass, db_host, db_port, db_name]):
            escaped = quote_plus(str(db_pass))
            env_values["DATABASE_URL"] = (
                f"mysql+pymysql://{db_user}:{escaped}@{db_host}:{db_port}/{db_name}"
            )
            generation_log["DATABASE_URL"] = "Constructed from DB components (internal)"
            host_port = self._get_host_port_from_compose_service(
                DEFAULT_DB_SERVICE_NAME, DEFAULT_DB_CONTAINER_PORT
            )
            if host_port:
                env_values["SPECIAL_DB_URL"] = (
                    f"mysql+pymysql://{db_user}:{escaped}@localhost:{host_port}/{db_name}"
                )
                generation_log["SPECIAL_DB_URL"] = (
                    f"Constructed using host port ({host_port})"
                )

        if not env_values.get("HF_CACHE_PATH"):
            env_values["HF_CACHE_PATH"] = os.path.join(
                os.path.expanduser("~"), ".cache", "huggingface"
            )
            generation_log["HF_CACHE_PATH"] = f"Auto-resolved for {_platform.system()}"

        try:
            env_values["PDAVID_VERSION"] = importlib.metadata.version(
                "projectdavid-platform"
            )
            generation_log["PDAVID_VERSION"] = "Auto-resolved from installed package"
        except importlib.metadata.PackageNotFoundError:
            env_values["PDAVID_VERSION"] = "latest"
            generation_log["PDAVID_VERSION"] = (
                "Package not found — defaulting to latest"
            )

        if self.managed_runtime:
            self.log.info(
                "Managed runtime bootstrap: optional user configuration "
                "will not be inherited from the shell."
            )
        else:
            self._prompt_user_required(
                env_values,
                generation_log,
            )

        env_lines = [
            f"# Auto-generated by projectdavid-platform — {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
            "# Update optional values any time with:",
            "#   pdavid configure --set HF_TOKEN=<token>",
            "#   pdavid configure --interactive",
            "",
        ]
        processed: set = set()
        for section, keys in self._ENV_STRUCTURE.items():
            env_lines += [
                "#############################",
                f"# {section}",
                "#############################",
            ]
            found = False
            for key in keys:
                if key in env_values:
                    value = str(env_values[key])
                    if any(c in value for c in [" ", "#", "="]):
                        esc = value.replace("\\", "\\\\").replace('"', '\\"')
                        env_lines.append(f'{key}="{esc}"')
                    else:
                        env_lines.append(f"{key}={value}")
                    processed.add(key)
                    found = True
            if not found:
                env_lines.append("# (No variables configured for this section)")
            env_lines.append("")

        remaining = sorted(set(env_values.keys()) - processed)
        if remaining:
            env_lines += [
                "#############################",
                "# Other (Uncategorized)",
                "#############################",
            ]
            for key in remaining:
                value = str(env_values[key])
                if any(c in value for c in [" ", "#", "="]):
                    esc = value.replace("\\", "\\\\").replace('"', '\\"')
                    env_lines.append(f'{key}="{esc}"')
                else:
                    env_lines.append(f"{key}={value}")
            env_lines.append("")

        Path(self._ENV_FILE).write_text("\n".join(env_lines), encoding="utf-8")
        self.log.info("'%s' generated successfully.", self._ENV_FILE)
        self._print_summary(env_values)

    def _print_summary(self, env_values: dict):
        typer.echo("\n" + "=" * 60)
        typer.echo("  Key Configuration Summary")
        typer.echo("  (Do not share this output — it contains live secrets)")
        typer.echo("=" * 60)
        for key in self._SUMMARY_KEYS:
            value = env_values.get(key, "<not set>")
            typer.echo(f"  {key:<24}: {value}")
        typer.echo("=" * 60)
        typer.echo(
            "\n  Use ADMIN_API_KEY to bootstrap the admin user:\n"
            "    pdavid bootstrap-admin\n"
        )

    def _migrate_generated_env_defaults(self, env_path: Path) -> None:
        """Reconcile known obsolete defaults in a generated runtime .env.

        Deliberately do not rewrite secrets or arbitrary user-set values. A pip
        installation cannot locate all runtime directories, so this migration
        executes on the next pdavid invocation, before load_dotenv and Compose.
        """
        with env_path.open("r", encoding="utf-8-sig") as handle:
            generated_header = handle.readline().strip()

        if not generated_header.startswith("# Auto-generated by projectdavid-platform"):
            self.log.debug("Preserving unmanaged .env; no default migration applied")
            return

        current_values = dotenv_values(env_path)
        migrated = []

        for key, replacements in self._ENV_DEFAULT_MIGRATIONS.items():
            expected_default = self._DEFAULT_VALUES[key]

            if key not in current_values:
                # The key did not exist in an older generated runtime.
                replacement = expected_default
            else:
                current_value = current_values[key]

                if current_value is None:
                    continue

                candidate = replacements.get(current_value)

                if candidate is None:
                    # Custom value, deliberately blank, or already current.
                    continue

                replacement = candidate

            if replacement != expected_default:
                raise RuntimeError(
                    f"Default migration for {key} disagrees with packaged default"
                )

            set_key(str(env_path), key, replacement, quote_mode="never")
            migrated.append(key)

        if migrated:
            self.log.info(
                "Reconciled generated .env defaults: %s (secrets preserved)",
                ", ".join(migrated),
            )

    def _check_for_required_env_file(self):
        env_path = Path(self._ENV_FILE)
        runtime_identity_path = Path(".projectdavid-instance-id")

        if not env_path.exists() and runtime_identity_path.is_file():
            message = (
                "Existing Project David runtime identity was found, "
                "but .env is missing. Refusing to generate replacement "
                "secrets because persistent runtime state may depend on "
                "the original credentials. Credential/configuration "
                "recovery is required."
            )

            self._emit_error(
                "ENV_RECOVERY_REQUIRED",
                message,
            )
            self.log.error(message)

            raise SystemExit(1)

        if not os.path.exists(self._ENV_FILE):
            self.log.warning(
                "'%s' not found - generating...",
                self._ENV_FILE,
            )
            self._generate_dot_env_file()
        else:
            self.log.info(
                "'%s' exists - reconciling generated defaults and loading.",
                self._ENV_FILE,
            )
            self._migrate_generated_env_defaults(env_path)
            reconcile_env(
                env_path,
                generated_names=self._GENERATED_SECRETS,
                defaults=self._DEFAULT_VALUES,
            )

        load_dotenv(
            dotenv_path=self._ENV_FILE,
            override=True,
        )

    def _configure_shared_path(self):
        system = _platform.system().lower()
        shared_path = os.environ.get("SHARED_PATH")
        if not shared_path:
            base = os.path.expanduser("~")
            shared_path = {
                "windows": os.path.join(base, "entities_share"),
                "linux": os.path.join(base, ".local", "share", "entities_share"),
                "darwin": os.path.join(
                    base, "Library", "Application Support", "entities_share"
                ),
            }.get(system, os.path.abspath("./entities_share"))
            os.environ["SHARED_PATH"] = shared_path
            self.log.info("Defaulting SHARED_PATH to: %s", shared_path)
        try:
            Path(shared_path).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.log.error("Failed to create shared directory %s: %s", shared_path, e)

    def _configure_hf_cache_path(self):
        hf_path = os.environ.get("HF_CACHE_PATH", "").strip()
        if not hf_path:
            hf_path = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
            os.environ["HF_CACHE_PATH"] = hf_path
            self.log.info("Defaulting HF_CACHE_PATH to: %s", hf_path)

    def _merge_env_for_training(self) -> None:
        env_path = Path(self._ENV_FILE)
        if not env_path.exists():
            return

        content = env_path.read_text(encoding="utf-8")
        injected: List[str] = []

        if (
            not re.search(r"^RAY_ADDRESS=", content, re.MULTILINE)
            and not os.environ.get("RAY_ADDRESS", "").strip()
        ):
            ray_address = self._prompt_ray_node_role()
            content += "\n# Added by pdavid --training overlay\n"
            content += f"RAY_ADDRESS={ray_address}\n"
            os.environ["RAY_ADDRESS"] = ray_address
            injected.append(
                f"RAY_ADDRESS={'(head node)' if not ray_address else ray_address}"
            )

        forge_defaults = {
            "TRAINING_PROFILE": "laptop",
            "RAY_DASHBOARD_PORT": "8265",
            "RAY_CLIENT_SERVER_PORT": "10001",
        }
        for key, default in forge_defaults.items():
            if re.search(rf"^{re.escape(key)}=", content, re.MULTILINE):
                continue
            if os.environ.get(key, "").strip():
                continue
            content += f"{key}={default}\n"
            os.environ[key] = default
            injected.append(f"{key}={default}")
            self.log.info("Injected '%s=%s' into .env", key, default)

        if injected:
            env_path.write_text(content, encoding="utf-8")
            typer.echo(
                f"\n  Added {len(injected)} variable(s) to .env for Sovereign Forge:\n"
                + "\n".join(f"    {k}" for k in injected)
                + "\n  Edit them any time: pdavid configure --set KEY=VALUE\n"
            )
            typer.echo("=" * 60 + "\n")

    def _prompt_ray_node_role(self) -> str:
        if not sys.stdin.isatty():
            self.log.info(
                "Non-interactive environment — defaulting to Ray HEAD node (RAY_ADDRESS='')."
            )
            return ""

        typer.echo("\n" + "=" * 60)
        typer.echo("  Sovereign Forge — Node Role Configuration")
        typer.echo("=" * 60)

        is_worker = typer.confirm(
            "  Is this a WORKER node joining an existing cluster?", default=False
        )

        if not is_worker:
            typer.echo(
                "\n  HEAD NODE configured.\n"
                "    Ray cluster will start on this machine.\n"
                "    Dashboard: http://localhost:80/ray/\n"
            )
            return ""

        head_ip = typer.prompt("  Head node IP address", default="192.168.1.10")
        ray_port = typer.prompt("  Ray client port", default="10001")
        ray_address = f"ray://{head_ip}:{ray_port}"
        typer.echo(
            f"\n  WORKER NODE configured.\n"
            f"    Will join cluster at: {ray_address}\n"
        )
        return ray_address

    def _compose_owns_host_port(self, port: int) -> bool:
        try:
            compose_result = self._run_command(
                ["docker", "compose"] + self._compose_files() + ["ps", "-q"],
                check=False,
                capture_output=True,
                suppress_logs=True,
            )

            if compose_result.returncode != 0:
                return False

            compose_container_ids = {
                line.strip()
                for line in (compose_result.stdout or "").splitlines()
                if line.strip()
            }

            if not compose_container_ids:
                return False

            published_result = self._run_command(
                [
                    "docker",
                    "ps",
                    "--filter",
                    f"publish={port}",
                    "--format",
                    "{{.ID}}",
                ],
                check=False,
                capture_output=True,
                suppress_logs=True,
            )

            if published_result.returncode != 0:
                return False

            published_container_ids = {
                line.strip()
                for line in (published_result.stdout or "").splitlines()
                if line.strip()
            }

            return any(
                compose_id.startswith(published_id)
                or published_id.startswith(compose_id)
                for compose_id in compose_container_ids
                for published_id in published_container_ids
            )
        except Exception:
            return False

    def _check_port_conflicts(self, ports: dict) -> bool:
        blocked = []
        warned = []

        for port, (label, level) in ports.items():
            try:
                with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as sock:
                    sock.settimeout(1)
                    in_use = sock.connect_ex(("127.0.0.1", port)) == 0
            except Exception:
                in_use = False

            if in_use:
                if self._compose_owns_host_port(port):
                    self.log.info(
                        "Port %s (%s) is already owned by this "
                        "Project David runtime; existing infrastructure "
                        "will be reconciled.",
                        port,
                        label,
                    )
                    continue

                if level == "warn":
                    warned.append((port, label))
                else:
                    blocked.append((port, label))

        for port, label in warned:
            self.log.warning(
                "Port %s (%s) is in use. The worker will attempt to handle this automatically.",
                port,
                label,
            )

        if blocked:
            self._emit_error(
                "PORT_CONFLICT",
                "Required local ports are already in use.",
            )
            typer.echo("\n" + "=" * 60, err=True)
            typer.echo("  Port conflict — startup blocked", err=True)
            typer.echo("=" * 60, err=True)
            for port, label in blocked:
                typer.echo(f"  Port {port} ({label}) is already in use.", err=True)
            typer.echo(
                "\n  Free the ports above and re-run:\n"
                "    pdavid --mode down\n"
                "    pdavid --mode up --training\n",
                err=True,
            )
            typer.echo("=" * 60 + "\n", err=True)
            return False

        return True

    def _validate_secrets(self):
        failed = False
        for key in self._GENERATED_SECRETS:
            if os.environ.get(key, "") in self._INSECURE_VALUES:
                self.log.error(
                    "Insecure value for '%s'. Repair the setting; preserve existing credentials.",
                    key,
                )
                failed = True
        token = os.environ.get("INGESTION_QUERY_TOKEN", "")
        if re.fullmatch(r"[0-9a-f]{64}", token) is None or token == "0" * 64:
            self.log.error("Invalid INGESTION_QUERY_TOKEN; refusing startup.")
            failed = True
        if failed:
            raise SystemExit(1)
        for key in self._USER_REQUIRED:
            if not os.environ.get(key, "").strip():
                self.log.warning(
                    "'%s' not set — HuggingFace / gated model features unavailable. "
                    "Set with: pdavid configure --set %s=<value>",
                    key,
                    key,
                )

    def _is_container_running(self, container_name: str) -> bool:
        try:
            result = self._run_command(
                [
                    "docker",
                    "ps",
                    "--filter",
                    f"name=^{container_name}$",
                    "--format",
                    "{{.Names}}",
                ],
                capture_output=True,
                check=False,
                suppress_logs=True,
            )
            return result.stdout.strip() == container_name
        except Exception:
            return False

    def _persist_admin_api_key(self, api_key: str) -> None:
        """Persist the real admin credential returned by Project David Core."""
        if not api_key or not api_key.startswith("ad_"):
            raise ValueError("Invalid Project David admin API key")

        set_key(self._ENV_FILE, "ADMIN_API_KEY", api_key)
        os.environ["ADMIN_API_KEY"] = api_key
        self.log.info("Project David ADMIN_API_KEY persisted from Core bootstrap.")

    @staticmethod
    def _extract_json_payload(output: str) -> dict:
        """Extract the bootstrap JSON object from command output.

        Runtime logging may appear around the machine-readable line, so parse
        backwards and accept the final object that carries a bootstrap status.
        """
        for line in reversed(output.splitlines()):
            candidate = line.strip()
            if not candidate.startswith("{"):
                continue
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "status" in payload:
                return payload

        raise ValueError("Project David bootstrap did not return a valid JSON result")

    @staticmethod
    def _extract_legacy_bootstrap(output: str) -> dict:
        """Normalize bootstrap output from Core releases that predate --json."""
        api_key_match = re.search(r"API KEY\s*:\s*(ad_[^\s]+)", output)
        user_id_match = re.search(r"User ID\s*:\s*([^\s]+)", output)
        prefix_match = re.search(r"Prefix\s*:\s*([^\s]+)", output)

        if api_key_match:
            api_key = api_key_match.group(1)
            return {
                "status": "ok",
                "user_id": (user_id_match.group(1) if user_id_match else None),
                "email": None,
                "key_prefix": (prefix_match.group(1) if prefix_match else api_key[:8]),
                "user_created": None,
                "key_created": True,
                "api_key": api_key,
                "protocol": "legacy",
            }

        existing_prefix = re.search(
            r"already has an API key \(prefix=([^)]+)\)", output
        )
        if existing_prefix:
            return {
                "status": "ok",
                "user_id": None,
                "email": None,
                "key_prefix": existing_prefix.group(1),
                "user_created": None,
                "key_created": False,
                "api_key": None,
                "protocol": "legacy",
            }

        raise ValueError("Unable to parse Project David legacy bootstrap output")

    @staticmethod
    def _json_protocol_unsupported(output: str) -> bool:
        lowered = output.lower()
        return "--json" in lowered and any(
            marker in lowered
            for marker in (
                "no such option",
                "unexpected extra argument",
                "unrecognized arguments",
            )
        )

    def _resolve_db_credentials(self):
        """
        Resolve DB credentials from environment for use in docker exec mysql commands.
        Returns (user, password, database) or raises SystemExit.
        """
        load_dotenv(dotenv_path=self._ENV_FILE, override=False)
        user = os.environ.get("MYSQL_USER", "")
        password = os.environ.get("MYSQL_PASSWORD", "")
        database = os.environ.get("MYSQL_DATABASE", "entities_db")
        if not user or not password:
            typer.echo(
                "\n  [error] MYSQL_USER or MYSQL_PASSWORD not found in .env.\n"
                "  Ensure the stack has been initialised with: pdavid --mode up\n",
                err=True,
            )
            raise SystemExit(1)
        return user, password, database

    def _handle_up(self):
        load_dotenv(dotenv_path=self._ENV_FILE, override=True)
        self._validate_secrets()

        release_override = getattr(
            self.args,
            "release_override",
            None,
        )

        if release_override and getattr(
            self.args,
            "pull",
            False,
        ):
            self._emit_error(
                "RELEASE_OVERRIDE_PULL_CONFLICT",
                ("A prepared release override cannot be combined " "with --pull."),
            )

            typer.echo(
                ("[error] --release-override cannot be combined " "with --pull."),
                err=True,
            )

            raise SystemExit(1)

        if not release_override:
            self._check_version_upgrade()

        up_cmd = ["docker", "compose"] + self._compose_files() + ["up"]
        if not getattr(self.args, "attached", False):
            up_cmd.append("-d")
        if getattr(self.args, "build_before_up", False):
            up_cmd.append("--build")
        if getattr(self.args, "force_recreate", False):
            up_cmd.append("--force-recreate")
        if getattr(self.args, "pull", False):
            up_cmd.extend(["--pull", "always"])

        exclude = set(getattr(self.args, "exclude", None) or [])
        target = list(getattr(self.args, "services", None) or [])

        if exclude:
            all_svcs = self._get_all_services()
            unknown = exclude - set(all_svcs)
            if unknown:
                self.log.warning(
                    "Excluded service(s) not found in compose file (typo?): %s",
                    ", ".join(sorted(unknown)),
                )
            if target:
                target = [s for s in target if s not in exclude]
            else:
                target = [s for s in all_svcs if s not in exclude]

        if target:
            up_cmd.extend(target)

        try:
            self._run_compose_up_with_progress(
                up_cmd,
                target,
            )

            self._emit_progress(
                "service_booting",
            )

            self.log.info("Stack started successfully.")
        except subprocess.CalledProcessError:
            raise SystemExit(1)

    def _handle_down(self):
        target_services = getattr(self.args, "services", None) or []
        down_cmd = ["docker", "compose"] + self._compose_files()

        # Include both optional Ray profiles during shutdown so a plain
        # `pdavid --mode down_only` also tears down whichever inference/training
        # profile was started previously.
        if not getattr(self.args, "vllm", False):
            down_cmd += ["--profile", "vllm"]
        if not getattr(self.args, "training", False):
            down_cmd += ["--profile", "training"]

        down_cmd += ["down", "--remove-orphans"]

        if getattr(self.args, "clear_volumes", False):
            down_cmd.append("--volumes")
        if target_services:
            down_cmd.extend(target_services)
        self._run_command(down_cmd, check=False)

    def _handle_build(self):
        target_services = getattr(self.args, "services", None) or []
        build_cmd = ["docker", "compose"] + self._compose_files() + ["build"]
        if getattr(self.args, "no_cache", False):
            build_cmd.append("--no-cache")
        if getattr(self.args, "parallel", False):
            build_cmd.append("--parallel")
        if target_services:
            build_cmd.extend(target_services)
        try:
            self._run_command(build_cmd, check=True)
        except subprocess.CalledProcessError:
            raise SystemExit(1)

    def _handle_logs(self):
        target_services = getattr(self.args, "services", None) or []
        logs_cmd = ["docker", "compose"] + self._compose_files() + ["logs"]
        if getattr(self.args, "follow", False):
            logs_cmd.append("-f")
        if getattr(self.args, "tail", None):
            logs_cmd.extend(["--tail", str(self.args.tail)])
        if getattr(self.args, "timestamps", False):
            logs_cmd.append("-t")
        if getattr(self.args, "no_log_prefix", False):
            logs_cmd.append("--no-log-prefix")
        if target_services:
            logs_cmd.extend(target_services)
        try:
            self._run_command(logs_cmd, check=False)
        except KeyboardInterrupt:
            pass

    def _handle_nuke(self):
        self.log.warning("NUKE MODE — this will destroy all stack data system-wide.")
        try:
            confirm = input("Type 'confirm nuke' to proceed: ")
        except EOFError:
            raise SystemExit(1)
        if confirm.strip() != "confirm nuke":
            raise SystemExit(0)
        self._run_command(
            [
                "docker",
                "compose",
                "--project-directory",
                str(Path.cwd()),
                "--env-file",
                self._env_file_abs,
                "-f",
                self.base_compose,
                "--profile",
                "vllm",
                "--profile",
                "training",
                "down",
                "--volumes",
                "--remove-orphans",
            ],
            check=False,
        )
        self._run_command(
            ["docker", "system", "prune", "-a", "--volumes", "--force"], check=True
        )
        self.log.info("Nuke complete.")

    def _ensure_api_running(self, action: str):
        if not self._is_container_running(API_CONTAINER_NAME):
            self.log.error(
                "Container '%s' is not running. Start the stack first:\n  pdavid --mode up",
                API_CONTAINER_NAME,
            )
            raise SystemExit(1)

    def exec_bootstrap_admin(self, db_url: Optional[str] = None) -> dict:
        """Bootstrap Core and return a normalized machine-readable result.

        New Core images are queried using the JSON protocol.  Older Core images
        are supported by a one-time fallback to their human-readable output.
        Project David Core remains the sole authority that creates the key.
        """
        self._ensure_api_running("bootstrap-admin")
        resolved_db_url = db_url or os.environ.get("DATABASE_URL")
        if not resolved_db_url:
            self.log.error(
                "No database URL available. "
                "Ensure DATABASE_URL is set in .env or pass --db-url explicitly."
            )
            raise SystemExit(1)

        base_cmd = [
            "docker",
            "compose",
            "--project-directory",
            str(Path.cwd()),
            "--env-file",
            self._env_file_abs,
            "-f",
            self.base_compose,
            "exec",
            "-T",
            API_SERVICE_NAME,
            "python",
            "/app/src/api/entities_api/cli/bootstrap_admin.py",
            "--db-url",
            resolved_db_url,
        ]

        # Preferred protocol: Core emits one structured bootstrap result.
        result = self._run_command(
            base_cmd + ["--json"],
            check=False,
            capture_output=True,
            suppress_logs=True,
        )
        combined = "\n".join(
            part
            for part in (
                getattr(result, "stdout", ""),
                getattr(result, "stderr", ""),
            )
            if part
        )

        if result.returncode == 0:
            try:
                payload = self._extract_json_payload(combined)
            except ValueError as exc:
                self.log.error(str(exc))
                raise SystemExit(1)
        else:
            if not self._json_protocol_unsupported(combined):
                self.log.error("Project David bootstrap failed:\n%s", combined.strip())
                raise SystemExit(1)

            self.log.info(
                "Core does not support bootstrap JSON protocol; "
                "falling back to legacy bootstrap output."
            )
            legacy = self._run_command(
                base_cmd,
                check=False,
                capture_output=True,
                suppress_logs=True,
            )
            legacy_output = "\n".join(
                part
                for part in (
                    getattr(legacy, "stdout", ""),
                    getattr(legacy, "stderr", ""),
                )
                if part
            )

            if legacy.returncode != 0:
                self.log.error(
                    "Legacy Project David bootstrap failed:\n%s",
                    legacy_output.strip(),
                )
                raise SystemExit(1)

            try:
                payload = self._extract_legacy_bootstrap(legacy_output)
            except ValueError as exc:
                self.log.error(str(exc))
                raise SystemExit(1)

        if payload.get("status") != "ok":
            self.log.error(
                "Project David bootstrap returned an error result: %s", payload
            )
            raise SystemExit(1)

        api_key = payload.get("api_key")
        prefix = payload.get("key_prefix")

        if api_key:
            # Persist the actual plaintext generated and registered by Core.
            self._persist_admin_api_key(str(api_key))
        else:
            # Core already has a hashed key and therefore cannot return plaintext.
            # Platform must already possess the original plaintext from first boot.
            existing = os.environ.get("ADMIN_API_KEY", "").strip()
            if not existing:
                self.log.error(
                    "Project David already has an admin key, but Platform no "
                    "longer possesses its plaintext. Credential recovery/rotation "
                    "is required."
                )
                raise SystemExit(1)

            if prefix and not existing.startswith(str(prefix)):
                self.log.error(
                    "Stored ADMIN_API_KEY does not match the Project David "
                    "admin key prefix (%s). Credential recovery/rotation is "
                    "required.",
                    prefix,
                )
                raise SystemExit(1)

            payload["api_key"] = existing

        payload["protocol"] = payload.get("protocol", "json-v1")
        self.log.info("bootstrap-admin finished.")
        return payload

    def run(self):
        mode = getattr(self.args, "mode", "up")

        if getattr(self.args, "gpu", False):
            typer.echo(
                "\n  [deprecated] --gpu is no longer needed. Use --vllm for the\n"
                "  Ray Serve/vLLM inference substrate, --ollama for Ollama,\n"
                "  or --training for the full Sovereign Forge stack.\n",
                err=True,
            )

        self.log.info("Mode: %s", mode)

        if getattr(self.args, "nuke", False):
            if not self._preflight():
                raise SystemExit(1)
            self._handle_nuke()
            return

        if mode in ("up", "both"):
            self._emit_progress("validating")

        if not self._preflight():
            raise SystemExit(1)

        if mode in ("up", "both"):
            self._prepare_required_images()

        if mode == "logs":
            self._handle_logs()
            return

        if mode == "down_only" or getattr(self.args, "down", False):
            self._handle_down()
            if mode == "down_only":
                return

        if mode == "build":
            self._handle_build()
            return

        if mode in ("up", "both"):
            if mode == "both":
                self._handle_build()
            self._handle_up()


# ---------------------------------------------------------------------------
# Worker node helper
# ---------------------------------------------------------------------------
class WorkerNodeOrchestrator:
    _ENV_FILE = ".env"

    def __init__(
        self,
        head_ip: str,
        ray_port: int,
        serve_port: int,
        hf_cache_path: Optional[str],
        shared_path: Optional[str],
        pull: bool,
        verbose: bool,
    ) -> None:
        self.head_ip = head_ip
        self.ray_port = ray_port
        self.serve_port = serve_port
        self.hf_cache_path = hf_cache_path or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        self.shared_path = shared_path or os.path.abspath("./shared_data")
        self.pull = pull
        self.is_windows = _platform.system() == "Windows"
        self.log = log

        if verbose:
            self.log.setLevel(logging.DEBUG)

    @property
    def ray_address(self) -> str:
        return f"ray://{self.head_ip}:{self.ray_port}"

    @property
    def node_id(self) -> str:
        return f"node_{_socket.gethostname()}"

    def _run_command(self, cmd_list, check=True, suppress_logs=False):
        if not suppress_logs:
            self.log.info("Running: %s", " ".join(str(c) for c in cmd_list))
        try:
            return subprocess.run(  # nosec B602 B603 B607
                cmd_list, check=check, shell=self.is_windows
            )
        except subprocess.CalledProcessError as e:
            self.log.error("Command failed (code %s).", e.returncode)
            if check:
                raise
            return e

    def _check_nvidia(self) -> bool:
        cmd = shutil.which("nvidia-smi")
        if not cmd:
            return False
        try:
            subprocess.run([cmd], check=True, capture_output=True)  # nosec B603
            return True
        except Exception:
            return False

    def _verify_head_reachable(self) -> bool:
        try:
            with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
                s.settimeout(5)
                result = s.connect_ex((self.head_ip, self.ray_port))
                return result == 0
        except Exception:
            return False

    def join(self) -> None:
        typer.echo("\n" + "=" * 60)
        typer.echo("  Sovereign Forge — Worker Node Join")
        typer.echo("=" * 60)
        typer.echo(f"  Head node     : {self.head_ip}")
        typer.echo(f"  Ray address   : {self.ray_address}")
        typer.echo(f"  Node ID       : {self.node_id}")
        typer.echo(f"  HF cache      : {self.hf_cache_path}")
        typer.echo(f"  Shared path   : {self.shared_path}")
        typer.echo("=" * 60 + "\n")

        if not shutil.which("docker"):
            typer.echo("[error] Docker not found in PATH.", err=True)
            raise SystemExit(1)

        if not self._check_nvidia():
            typer.echo(
                "[error] NVIDIA drivers / nvidia-smi not found.\n"
                f"Install the NVIDIA Container Toolkit: {_NVIDIA_TOOLKIT_INSTALL_URL}",
                err=True,
            )
            raise SystemExit(1)

        typer.echo("  Verifying connectivity to head node...")
        if not self._verify_head_reachable():
            typer.echo(
                f"\n  [error] Cannot reach head node at {self.head_ip}:{self.ray_port}.\n",
                err=True,
            )
            raise SystemExit(1)
        typer.echo("  Head node is reachable.\n")

        image = "thanosprime/projectdavid-core-inference-worker:latest"

        if self.pull:
            typer.echo(f"  Pulling latest image: {image}")
            self._run_command(["docker", "pull", image])
            typer.echo("")

        Path(self.shared_path).mkdir(parents=True, exist_ok=True)
        Path(self.hf_cache_path).mkdir(parents=True, exist_ok=True)

        cmd = [
            "docker",
            "run",
            "--rm",
            "--detach",
            "--name",
            f"inference_worker_{self.node_id}",
            "--gpus",
            "all",
            "--shm-size",
            "5g",
            "--runtime",
            "nvidia",
            "--env",
            f"RAY_ADDRESS={self.ray_address}",
            "--env",
            f"NODE_ID={self.node_id}",
            "--env",
            f"SERVE_HTTP_PORT={self.serve_port}",
            "--publish",
            f"{self.serve_port}:{self.serve_port}",
            "--env",
            "NVIDIA_VISIBLE_DEVICES=all",
            "--env",
            "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
            "--env",
            "HF_HOME=/root/.cache/huggingface",
            "--volume",
            f"{self.hf_cache_path}:/root/.cache/huggingface",
            "--env",
            "SHARED_PATH=/mnt/training_data",
            "--volume",
            f"{self.shared_path}:/mnt/training_data",
            "--env",
            "PYTHONUNBUFFERED=1",
            "--env",
            "RAY_IGNORE_VERSION_MISMATCH=1",
            "--restart",
            "unless-stopped",
            image,
        ]

        try:
            self._run_command(cmd, check=True)
            typer.echo("\n" + "=" * 60)
            typer.echo("  Worker node started successfully.")
            typer.echo(f"  Container  : inference_worker_{self.node_id}")
            typer.echo(f"  Ray cluster: {self.ray_address}")
            typer.echo(f"  Serve port : {self.serve_port}")
            typer.echo("\n  To follow logs:")
            typer.echo(f"    docker logs -f inference_worker_{self.node_id}")
            typer.echo("=" * 60 + "\n")
        except subprocess.CalledProcessError:
            typer.echo("\n  [error] Failed to start the worker container.\n", err=True)
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# CLI entry-points
# ---------------------------------------------------------------------------


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    runtime_dir: Optional[Path] = typer.Option(
        None,
        "--runtime-dir",
        help=(
            "Project David runtime instance directory. "
            "Contains .env, compose files, shared_data, and bootstrap state. "
            "Defaults to PDAVID_RUNTIME_HOME or the current working directory."
        ),
    ),
    release_override: Optional[Path] = typer.Option(
        None,
        "--release-override",
        help=(
            "Absolute path to a Q-prepared Compose release override. "
            "Images must already be present locally. "
            "Cannot be combined with --pull."
        ),
    ),
    mode: str = typer.Option(
        "up",
        "--mode",
        help="Stack action: up | build | both | down_only | logs",
        show_default=True,
    ),
    training: bool = typer.Option(
        False,
        "--training",
        help="Start the Sovereign Forge training stack. Requires NVIDIA GPU.",
    ),
    ollama: bool = typer.Option(
        False, "--ollama", help="Start Ollama local inference. Requires NVIDIA GPU."
    ),
    vllm: bool = typer.Option(
        False,
        "--vllm",
        help="Start the vLLM / Ray Serve inference stack. Requires NVIDIA GPU.",
    ),
    gpu: bool = typer.Option(
        False,
        "--gpu",
        help="[DEPRECATED] Use --training and/or --ollama instead.",
        hidden=True,
    ),
    services: Optional[List[str]] = typer.Option(
        None, "--services", help="Target specific service(s)."
    ),
    exclude: Optional[List[str]] = typer.Option(
        None, "--exclude", "-x", help="Exclude service(s) from 'up'."
    ),
    down: bool = typer.Option(False, "--down", help="Run 'down' before starting."),
    clear_volumes: bool = typer.Option(
        False, "--clear-volumes", "-v", help="Remove volumes on down."
    ),
    force_recreate: bool = typer.Option(
        False, "--force-recreate", help="Force-recreate containers."
    ),
    pull: bool = typer.Option(
        False, "--pull", help="Pull the latest container images before starting."
    ),
    attached: bool = typer.Option(
        False, "--attached", "-a", help="Run up in foreground."
    ),
    build_before_up: bool = typer.Option(
        False, "--build-before-up", help="Build before up."
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Build without cache."),
    parallel: bool = typer.Option(
        False, "--parallel", help="Build images in parallel."
    ),
    nuke: bool = typer.Option(
        False, "--nuke", help="DANGER: destroy all stack data. Requires confirmation."
    ),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output."),
    tail: Optional[int] = typer.Option(None, "--tail", help="Number of log lines."),
    timestamps: bool = typer.Option(
        False, "--timestamps", "-t", help="Show timestamps."
    ),
    no_log_prefix: bool = typer.Option(
        False, "--no-log-prefix", help="Omit service name prefix in logs."
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
    progress_json: bool = typer.Option(
        False,
        "--progress-json",
        help="Emit machine-readable lifecycle progress events.",
        hidden=True,
    ),
    managed_runtime: bool = typer.Option(
        False,
        "--managed-runtime",
        help="Refresh Platform-owned runtime configuration.",
        hidden=True,
    ),
) -> None:
    """Manage the Project David / Entities platform stack."""
    _activate_runtime_directory(
        runtime_dir,
        managed_runtime=managed_runtime,
    )

    if ctx.invoked_subcommand is not None:
        return

    valid_modes = {"up", "build", "both", "down_only", "logs"}
    if mode not in valid_modes:
        typer.echo(
            f"[error] Invalid --mode '{mode}'. Choose from: {', '.join(sorted(valid_modes))}",
            err=True,
        )
        raise SystemExit(1)

    if release_override is not None:
        if mode not in {"up", "both"}:
            raise typer.BadParameter(
                ("--release-override is only valid with " "--mode up or --mode both"),
                param_hint="--release-override",
            )

        if pull:
            raise typer.BadParameter(
                "--release-override cannot be combined with --pull",
                param_hint="--release-override",
            )

        release_override = release_override.expanduser()

        if not release_override.is_absolute():
            raise typer.BadParameter(
                "--release-override must be an absolute path",
                param_hint="--release-override",
            )

        release_override = release_override.resolve()

        if not release_override.is_file():
            raise typer.BadParameter(
                (
                    "Prepared release override does not exist "
                    f"or is not a file: {release_override}"
                ),
                param_hint="--release-override",
            )

    if clear_volumes:
        down = True

    args = SimpleNamespace(
        training=training,
        mode=mode,
        ollama=ollama,
        vllm=vllm,
        gpu=gpu,
        services=services or [],
        exclude=exclude or [],
        down=down,
        clear_volumes=clear_volumes,
        force_recreate=force_recreate,
        pull=pull,
        release_override=release_override,
        attached=attached,
        build_before_up=build_before_up,
        no_cache=no_cache,
        parallel=parallel,
        nuke=nuke,
        follow=follow,
        tail=tail,
        timestamps=timestamps,
        no_log_prefix=no_log_prefix,
        verbose=verbose,
        progress_json=progress_json,
        managed_runtime=managed_runtime,
    )

    try:
        orchestrator = Orchestrator(args)
        orchestrator.run()
    except KeyboardInterrupt:
        typer.echo("\nCancelled.")
        raise SystemExit(130)
    except SystemExit:
        raise
    except Exception as exc:
        typer.echo(f"[error] {exc}", err=True)
        raise SystemExit(1)


@app.command(name="worker")
def worker_node(
    join: str = typer.Option(
        ..., "--join", "-j", help="IP address of the Ray HEAD node to join."
    ),
    ray_port: int = typer.Option(
        10001, "--ray-port", help="Ray client server port on the head node."
    ),
    serve_port: int = typer.Option(
        8000, "--serve-port", help="Local port to expose Ray Serve HTTP on this worker."
    ),
    hf_cache_path: Optional[str] = typer.Option(
        None, "--hf-cache", help="Path to HuggingFace model cache."
    ),
    shared_path: Optional[str] = typer.Option(
        None, "--shared-path", help="Path to shared model/data storage."
    ),
    pull: bool = typer.Option(
        False, "--pull", help="Pull the latest inference-worker image before starting."
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """
    Join an existing Sovereign Forge Ray cluster as an inference worker node.

    Examples:\n
      pdavid worker --join 192.168.1.10\n
      pdavid worker --join 192.168.1.10 --ray-port 10001 --serve-port 8000\n
    """
    orchestrator = WorkerNodeOrchestrator(
        head_ip=join,
        ray_port=ray_port,
        serve_port=serve_port,
        hf_cache_path=hf_cache_path,
        shared_path=shared_path,
        pull=pull,
        verbose=verbose,
    )
    orchestrator.join()


@app.command()
def configure(
    set_var: Optional[List[str]] = typer.Option(
        None, "--set", "-s", help="Set KEY=VALUE in .env.", metavar="KEY=VALUE"
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Interactively prompt for user-required variables.",
    ),
) -> None:
    """
    Update variables in an existing .env without regenerating secrets.

    Examples:\n
      pdavid configure --set HF_TOKEN=hf_abc123\n
      pdavid configure --interactive\n
    """
    env_path = Path(Orchestrator._ENV_FILE)
    if not env_path.exists():
        typer.echo(
            f"[error] '{Orchestrator._ENV_FILE}' not found. Run 'pdavid --mode up' first.",
            err=True,
        )
        raise SystemExit(1)

    load_dotenv(dotenv_path=env_path, override=True)
    updates: dict = {}

    if set_var:
        for item in set_var:
            if "=" not in item:
                typer.echo(f"[error] Invalid format '{item}'. Use KEY=VALUE.", err=True)
                raise SystemExit(1)
            key, _, value = item.partition("=")
            updates[key.strip()] = value.strip()

    if interactive:
        typer.echo("\n" + "=" * 60)
        typer.echo("  Interactive Configuration")
        typer.echo("=" * 60)
        for key, (label, help_text, hide) in Orchestrator._USER_REQUIRED.items():
            current = os.environ.get(key, "")
            status = "(currently set)" if current else "(currently blank)"
            typer.echo(f"  {help_text}\n")
            value = typer.prompt(
                f"  {label} {status}", default="", show_default=False, hide_input=hide
            )
            if value.strip():
                updates[key] = value.strip()
        typer.echo("=" * 60 + "\n")

    if not updates:
        typer.echo("Nothing to update. Use --set KEY=VALUE or --interactive.")
        raise SystemExit(0)

    content = env_path.read_text(encoding="utf-8")
    for key, value in updates.items():
        if any(c in value for c in [" ", "#", "="]):
            esc = value.replace("\\", "\\\\").replace('"', '\\"')
            new_line = f'{key}="{esc}"'
        else:
            new_line = f"{key}={value}"
        pattern = re.compile(rf"^{re.escape(key)}=.*$", re.MULTILINE)
        if pattern.search(content):
            content = pattern.sub(new_line, content)
        else:
            content += f"\n# Added by pdavid configure\n{new_line}\n"

    env_path.write_text(content, encoding="utf-8")
    typer.echo(f"Updated {len(updates)} variable(s): {', '.join(updates.keys())}")

    dangerous = [k for k in updates if k in Orchestrator._DANGEROUS_ROTATION]
    requires_down = [k for k in updates if k in Orchestrator._REQUIRES_DOWN]

    if dangerous:
        typer.echo(
            f"\nWARNING: {', '.join(dangerous)} cannot be safely rotated on a live stack."
        )
    elif requires_down:
        typer.echo(
            f"\n  Note: {', '.join(requires_down)} require a full restart:\n"
            "    pdavid --mode down\n"
            "    pdavid --mode up"
        )
    else:
        typer.echo("\n  Restart to apply: pdavid --mode up --force-recreate")


@app.command(name="bootstrap-admin")
def bootstrap_admin(
    db_url: Optional[str] = typer.Option(
        None,
        "--db-url",
        help="Override DATABASE_URL.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit a machine-readable bootstrap result.",
    ),
    credential_file: Optional[Path] = typer.Option(
        None,
        "--credential-file",
        help=(
            "Atomically write the canonical Project David admin credential "
            "to this file and omit the plaintext credential from output."
        ),
    ),
) -> None:
    """
    Provision the default admin user inside the running API container.

    When --credential-file is supplied, the canonical admin credential is
    written directly to that file and is removed from the command result.
    This is the preferred contract for Q and other local orchestrators.
    """
    args = SimpleNamespace(
        verbose=verbose,
        training=False,
        ollama=False,
        vllm=False,
        gpu=False,
    )

    orchestrator = Orchestrator(args)

    result = orchestrator.exec_bootstrap_admin(
        db_url=db_url,
    )

    if credential_file is not None:
        result = handoff_admin_credential(
            result,
            credential_file,
        )

    if json_output:
        typer.echo(
            json.dumps(
                result,
                separators=(",", ":"),
            )
        )
        return

    typer.echo("\n" + "=" * 60)
    typer.echo("  Bootstrap complete.")
    typer.echo(f"  Admin user : {result.get('user_id') or 'existing'}")
    typer.echo(f"  Key prefix : {result.get('key_prefix') or 'unknown'}")
    typer.echo(f"  Key created: " f"{'yes' if result.get('key_created') else 'no'}")

    if credential_file is not None:
        typer.echo(f"  Credential handoff: " f"{result.get('credential_file')}")

    typer.echo("  ADMIN_API_KEY is stored in the platform .env.")
    typer.echo("=" * 60 + "\n")


@app.command(name="cache")
def cache_inspect(
    node: str = typer.Option(
        INFERENCE_WORKER_CONTAINER, "--node", help="Container name to inspect."
    ),
    list_cache: bool = typer.Option(
        False, "--list", "-l", help="Scan and list all cached models."
    ),
    download: Optional[str] = typer.Option(
        None, "--download", "-d", help="Download a model by HuggingFace repo ID."
    ),
    delete: Optional[str] = typer.Option(
        None, "--delete", help="Remove a model from the cache by repo ID."
    ),
    disk_usage: bool = typer.Option(
        False, "--disk-usage", "-u", help="Show disk usage per cached model."
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output for cache listing.",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """
    Manage the HuggingFace model cache used by the inference worker.

    Examples:\n
      pdavid cache --list\n
      pdavid cache --list --json\n
      pdavid cache --download Qwen/Qwen2.5-VL-7B-Instruct-AWQ\n
      pdavid cache --delete Qwen/Qwen2.5-VL-3B-Instruct-AWQ\n
      pdavid cache --disk-usage\n
      pdavid cache --list --node inference_worker_2\n
    """
    args = SimpleNamespace(
        verbose=verbose,
        training=False,
        ollama=False,
        vllm=False,
        gpu=False,
    )
    o = Orchestrator(args)

    if not any([list_cache, download, delete, disk_usage]):
        list_cache = True

    if json_output and not list_cache:
        typer.echo(
            json.dumps(
                {
                    "status": "error",
                    "error": "--json currently supports cache listing only",
                }
            )
        )
        raise SystemExit(2)

    def _parse_cache_directory_name(cache_name: str) -> Optional[str]:
        if not cache_name.startswith("models--"):
            return None

        encoded_model_id = cache_name[len("models--") :]
        namespace, separator, model_name = encoded_model_id.partition("--")

        if not separator or not namespace or not model_name:
            return None

        return f"{namespace}/{model_name}"

    def _list_host_cached_models() -> list[dict]:
        hf_cache_path = os.environ.get("HF_CACHE_PATH", "").strip()

        if not hf_cache_path:
            hf_cache_path = os.path.join(
                os.path.expanduser("~"),
                ".cache",
                "huggingface",
            )

        hub_path = Path(hf_cache_path).expanduser().resolve() / "hub"

        if not hub_path.exists() or not hub_path.is_dir():
            return []

        models: list[dict] = []

        for entry in hub_path.iterdir():
            if not entry.is_dir():
                continue

            hf_model_id = _parse_cache_directory_name(entry.name)

            if hf_model_id is None:
                continue

            models.append(
                {
                    "hf_model_id": hf_model_id,
                }
            )

        models.sort(key=lambda item: item["hf_model_id"].lower())
        return models

    # Machine-readable discovery is deliberately host-side.
    # The HF cache is mounted into inference_worker, so the worker does not
    # need to be running merely to discover locally available model weights.
    if list_cache and json_output:
        models = _list_host_cached_models()

        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "node": node,
                    "count": len(models),
                    "models": models,
                }
            )
        )

        return

    # Human-facing inspection and mutating cache operations still execute
    # inside the inference worker.
    if not o._is_container_running(node):
        typer.echo(
            f"\n  [error] Container '{node}' is not running.\n"
            f"  Start the inference stack first:\n"
            f"    pdavid --mode up --vllm\n"
            f"  or the full training stack:\n"
            f"    pdavid --mode up --training\n",
            err=True,
        )
        raise SystemExit(1)

    def _exec(cmd: list) -> str:
        try:
            result = subprocess.run(  # nosec B602 B603 B607
                ["docker", "exec", node] + cmd,
                check=True,
                text=True,
                capture_output=True,
                shell=o.is_windows,
            )

            stdout = result.stdout or ""
            stderr = result.stderr or ""

            if stdout:
                typer.echo(stdout)

            if stderr:
                typer.echo(stderr, err=True)

            return stdout

        except subprocess.CalledProcessError as e:
            typer.echo(
                f"\n  [error] Command failed (code {e.returncode}).\n",
                err=True,
            )

            if e.stdout:
                typer.echo(e.stdout)

            if e.stderr:
                typer.echo(e.stderr, err=True)

            raise SystemExit(1)

    if list_cache:
        typer.echo(f"\n  HuggingFace cache — {node}")
        typer.echo("=" * 60)
        _exec(["hf", "cache", "ls"])

    if disk_usage:
        typer.echo(f"\n  Disk usage per model — {node}")
        typer.echo("=" * 60)
        _exec(["du", "-sh", "/root/.cache/huggingface/hub/"])

        typer.echo("\n  Per model:")
        _exec(
            [
                "bash",
                "-c",
                (
                    "du -sh /root/.cache/huggingface/hub/models--* "
                    "2>/dev/null || echo '  (no models cached)'"
                ),
            ]
        )

    if download:
        typer.echo(f"\n  Downloading: {download}")
        typer.echo("=" * 60)
        _exec(["hf", "download", download])
        typer.echo(f"\n  Done. Run 'pdavid cache --list --node {node}' to verify.")

    if delete:
        cache_name = "models--" + delete.replace("/", "--")
        cache_path = f"/root/.cache/huggingface/hub/{cache_name}"

        typer.echo(f"\n  Deleting: {delete}")
        typer.echo(f"  Path    : {cache_path}")
        typer.echo("=" * 60)

        confirmed = typer.confirm(
            f"  Remove {cache_name} from {node}?",
            default=False,
        )

        if not confirmed:
            typer.echo("  Aborted.")
            raise SystemExit(0)

        _exec(["rm", "-rf", cache_path])

        typer.echo(f"  Deleted. Run 'pdavid cache --list --node {node}' to verify.")


@app.command(name="db")
def db_manage(
    status: bool = typer.Option(
        False,
        "--status",
        "-s",
        help="Show active inference deployments from the database.",
    ),
    nuke_deployments: bool = typer.Option(
        False,
        "--nuke-deployments",
        help="Wipe the inference_deployments table. Requires confirmation.",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """
    Inspect and manage the platform database.

    Examples:\n
      pdavid db --status\n
      pdavid db --nuke-deployments\n
    """
    args = SimpleNamespace(
        verbose=verbose, training=False, ollama=False, vllm=False, gpu=False
    )
    o = Orchestrator(args)

    if not any([status, nuke_deployments]):
        status = True

    if not o._is_container_running(DB_CONTAINER_NAME):
        typer.echo(
            f"\n  [error] Database container '{DB_CONTAINER_NAME}' is not running.\n"
            f"  Start the stack first:\n    pdavid --mode up\n",
            err=True,
        )
        raise SystemExit(1)

    user, password, database = o._resolve_db_credentials()

    def _mysql(sql: str) -> None:
        try:
            result = subprocess.run(  # nosec B602 B603 B607
                [
                    "docker",
                    "exec",
                    DB_CONTAINER_NAME,
                    "mysql",
                    f"-u{user}",
                    f"-p{password}",
                    database,
                    "-e",
                    sql,
                ],
                check=True,
                text=True,
                capture_output=True,
                shell=o.is_windows,
            )
            if result.stdout:
                typer.echo(result.stdout)
            if result.stderr and "warning" not in result.stderr.lower():
                typer.echo(result.stderr, err=True)
        except subprocess.CalledProcessError as e:
            typer.echo(
                f"\n  [error] MySQL command failed (code {e.returncode}).\n", err=True
            )
            if e.stderr:
                typer.echo(e.stderr, err=True)
            raise SystemExit(1)

    if status:
        typer.echo(f"\n  Active inference deployments — {database}")
        typer.echo("=" * 60)
        _mysql(
            "SELECT id, node_id, status, gpu_memory_utilization, max_model_len, "
            "quantization, dtype, base_model_id FROM inference_deployments;"
        )

    if nuke_deployments:
        typer.echo("\n  This will wipe all records from inference_deployments.")
        typer.echo(
            "  Ray Serve will orphan and clean up existing deployments on next poll."
        )
        typer.echo("=" * 60)
        confirmed = typer.confirm("  Proceed?", default=False)
        if not confirmed:
            typer.echo("  Aborted.")
            raise SystemExit(0)
        _mysql("DELETE FROM inference_deployments;")
        typer.echo("\n  inference_deployments table cleared.")
        typer.echo(
            "  Run 'pdavid ray --deployments' to confirm Ray Serve has cleaned up."
        )


@app.command(name="ray")
def ray_manage(
    status: bool = typer.Option(
        False,
        "--status",
        "-s",
        help="Show Ray cluster status — nodes, resources, and GPU availability.",
    ),
    deployments: bool = typer.Option(
        False,
        "--deployments",
        "-d",
        help="List all active Ray Serve deployments and their replica health.",
    ),
    gpu: bool = typer.Option(
        False,
        "--gpu",
        "-g",
        help="Show GPU memory usage via nvidia-smi inside the inference worker.",
    ),
    dashboard: bool = typer.Option(
        False,
        "--dashboard",
        help="Print the Ray dashboard URL.",
    ),
    kill: Optional[str] = typer.Option(
        None,
        "--kill",
        "-k",
        help="Tear down a specific Ray Serve deployment by name.",
    ),
    kill_all: bool = typer.Option(
        False,
        "--kill-all",
        help="Tear down ALL active Ray Serve deployments and release GPU memory.",
    ),
    node: str = typer.Option(
        INFERENCE_WORKER_CONTAINER,
        "--node",
        help="Container name to target. Defaults to inference_worker.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON. Supported with --deployments.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable debug logging.",
    ),
) -> None:
    """
    Inspect and manage the Ray cluster and Ray Serve deployments.

    Examples:\n
      pdavid ray --status\n
      pdavid ray --deployments\n
      pdavid ray --deployments --json\n
      pdavid ray --gpu\n
      pdavid ray --dashboard\n
      pdavid ray --kill vllm_dep_WwY4uagFG1wDImm93xQ7qf\n
      pdavid ray --kill-all\n
      pdavid ray --status --node inference_worker_2\n
    """

    if json_output and not deployments:
        typer.echo(
            json.dumps(
                {
                    "status": "error",
                    "error": (
                        "--json is currently supported only " "with --deployments"
                    ),
                }
            )
        )
        raise SystemExit(2)

    args = SimpleNamespace(
        verbose=verbose,
        training=False,
        ollama=False,
        vllm=False,
        gpu=False,
    )

    o = Orchestrator(args)

    if not any(
        [
            status,
            deployments,
            gpu,
            dashboard,
            kill,
            kill_all,
        ]
    ):
        status = True

    if not o._is_container_running(node):
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "status": "error",
                        "error": "container_not_running",
                        "node": node,
                        "applications": [],
                    }
                )
            )
        else:
            typer.echo(
                f"\n  [error] Container '{node}' is not running.\n"
                f"  Start the inference stack first:\n"
                f"    pdavid --mode up --vllm\n"
                f"  or the full training stack:\n"
                f"    pdavid --mode up --training\n",
                err=True,
            )

        raise SystemExit(1)

    def _exec(
        cmd: list,
        check: bool = True,
        echo_stdout: bool = True,
    ) -> Optional[str]:
        try:
            result = subprocess.run(  # nosec B602 B603 B607
                ["docker", "exec", node] + cmd,
                check=check,
                text=True,
                capture_output=True,
                shell=o.is_windows,
            )

            if result.stdout and echo_stdout:
                typer.echo(
                    result.stdout,
                    nl=False,
                )

            if result.stderr:
                typer.echo(
                    result.stderr,
                    err=True,
                    nl=False,
                )

            return result.stdout

        except subprocess.CalledProcessError as e:
            if json_output:
                typer.echo(
                    json.dumps(
                        {
                            "status": "error",
                            "error": "command_failed",
                            "returncode": e.returncode,
                            "node": node,
                        }
                    )
                )
            else:
                typer.echo(
                    f"\n  [error] Command failed " f"(code {e.returncode}).\n",
                    err=True,
                )

                if e.stdout:
                    typer.echo(
                        e.stdout,
                        nl=False,
                    )

            if e.stderr:
                typer.echo(
                    e.stderr,
                    err=True,
                    nl=False,
                )

            raise SystemExit(1)

    if dashboard:
        typer.echo("\n  Ray dashboard: http://localhost:80/ray/")
        typer.echo("  Cluster nodes, GPU resources, " "and active Serve deployments.\n")

    if status:
        typer.echo(f"\n  Ray cluster status — {node}")
        typer.echo("=" * 60)

        _exec(
            [
                "python3",
                "-c",
                (
                    "import ray; "
                    "ray.init("
                    "address='auto', "
                    "ignore_reinit_error=True"
                    "); "
                    "print(ray.cluster_resources()); "
                    "print(ray.available_resources())"
                ),
            ]
        )

    if deployments:
        if json_output:
            raw_output = _exec(
                [
                    "python3",
                    "-c",
                    (
                        "import json, ray; "
                        "from ray import serve; "
                        "ray.init(address='auto', ignore_reinit_error=True); "
                        "s = serve.status(); "
                        "print(json.dumps({"
                        "'status': 'ok', "
                        f"'node': {node!r}, "
                        "'applications': ["
                        "{"
                        "'name': name, "
                        "'deployment_id': "
                        "name[5:] if name.startswith('vllm_dep_') else None, "
                        "'status': str(app.status)"
                        "} "
                        "for name, app in s.applications.items()"
                        "]"
                        "}))"
                    ),
                ],
                echo_stdout=False,
            )

            payload = raw_output.strip() if raw_output else ""

            if not payload:
                typer.echo(
                    json.dumps(
                        {
                            "status": "error",
                            "error": "empty_ray_response",
                            "node": node,
                            "applications": [],
                        }
                    )
                )
                raise SystemExit(1)

            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                typer.echo(
                    json.dumps(
                        {
                            "status": "error",
                            "error": "invalid_ray_response",
                            "node": node,
                            "applications": [],
                        }
                    )
                )
                raise SystemExit(1)

            typer.echo(
                json.dumps(
                    parsed,
                    separators=(",", ":"),
                )
            )

        else:
            typer.echo(f"\n  Ray Serve deployments — {node}")
            typer.echo("=" * 60)

            _exec(
                [
                    "python3",
                    "-c",
                    (
                        "from ray import serve; "
                        "import ray; "
                        "ray.init(address='auto', ignore_reinit_error=True); "
                        "serve.start(detached=True); "
                        "status = serve.status(); "
                        "[print(f'  {name:<45} {app.status}') "
                        "for name, app in status.applications.items()] "
                        "if status.applications "
                        "else print('  No active deployments.')"
                    ),
                ]
            )

    if gpu:
        typer.echo(f"\n  GPU memory usage — {node}")
        typer.echo("=" * 60)

        _exec(
            [
                "nvidia-smi",
                (
                    "--query-gpu="
                    "name,"
                    "memory.used,"
                    "memory.free,"
                    "memory.total,"
                    "utilization.gpu"
                ),
                "--format=csv,noheader,nounits",
            ]
        )

    if kill:
        typer.echo(f"\n  Killing deployment: {kill}")
        typer.echo("=" * 60)

        confirmed = typer.confirm(
            f"  This will tear down '{kill}' " "and free its GPU memory. Proceed?",
            default=False,
        )

        if not confirmed:
            typer.echo("  Aborted.")
            raise SystemExit(0)

        _exec(
            [
                "python3",
                "-c",
                (
                    "import ray; "
                    "ray.init("
                    "address='auto', "
                    "ignore_reinit_error=True"
                    "); "
                    "from ray import serve; "
                    "serve.start(detached=True); "
                    f"serve.delete({kill!r}); "
                    f"print("
                    f"'  Deployment {kill} deleted. "
                    f"GPU memory released.'"
                    f")"
                ),
            ]
        )

        typer.echo("\n  Run 'pdavid ray --deployments' " "to confirm.")

    if kill_all:
        typer.echo("\n  This will tear down ALL active " "Ray Serve deployments.")
        typer.echo("  All GPU memory will be released.")
        typer.echo("=" * 60)

        confirmed = typer.confirm(
            "  Proceed?",
            default=False,
        )

        if not confirmed:
            typer.echo("  Aborted.")
            raise SystemExit(0)

        _exec(
            [
                "python3",
                "-c",
                (
                    "import ray; "
                    "ray.init("
                    "address='auto', "
                    "ignore_reinit_error=True"
                    "); "
                    "from ray import serve; "
                    "serve.start(detached=True); "
                    "apps = "
                    "serve.status().applications; "
                    "[serve.delete(name) "
                    "for name in apps]; "
                    "print("
                    "f'  Deleted {len(apps)} "
                    "deployment(s). "
                    "GPU memory released.'"
                    ") if apps else print("
                    "'  No active deployments "
                    "to remove.'"
                    ")"
                ),
            ]
        )

        typer.echo(
            "\n  Run " "'pdavid db --nuke-deployments' " "to also clear the DB records."
        )


def entry_point():
    app()


if __name__ == "__main__":
    entry_point()
