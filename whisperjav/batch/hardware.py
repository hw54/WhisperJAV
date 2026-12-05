from __future__ import annotations

import os
import shutil
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path


AMD_GFX_OVERRIDE = "11.0.0"
AMD_SERIALIZE_KERNEL = "0"
MIGRAPHX_MODEL_CACHE_ENV = "ORT_MIGRAPHX_MODEL_CACHE_PATH"


def _prepend_path(env: MutableMapping[str, str], path: str) -> None:
    parts = [part for part in env.get("PATH", "").split(os.pathsep) if part]
    env["PATH"] = os.pathsep.join([path, *[part for part in parts if part != path]])


def _default_migraphx_model_cache_path(env: Mapping[str, str]) -> str:
    base = env.get("XDG_CACHE_HOME")
    if base:
        return str(Path(base).expanduser() / "whisperjav" / "migraphx_cache")
    return str(Path.home() / ".cache" / "whisperjav" / "migraphx_cache")


class HardwareAdapter(ABC):
    """Platform/accelerator adapter isolating OS & GPU vendor specifics from batch orchestration."""

    name: str = "generic"

    def prepare_process_env(
        self,
        env: MutableMapping[str, str],
        *,
        python_bin: Path | None = None,
    ) -> None:
        """Configure process environment variables for this platform/GPU before running ASR."""
        bin_dir = python_bin or Path(sys.executable).resolve().parent
        _prepend_path(env, str(bin_dir))
        env.setdefault("PYTHONFAULTHANDLER", "1")

    def maybe_reexec(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        """Optional OS-specific re-exec (e.g. Linux render group for ROCm); no-op by default."""
        return None

    def dual_asr_env(self, base_env: Mapping[str, str]) -> dict[str, str]:
        """Return subprocess environment for Stage 1B Dual-ASR."""
        return dict(base_env)

    @abstractmethod
    def dual_asr_attn_implementation(self) -> str:
        """Attention backend for HuggingFace Whisper Stage 1B ('eager' or 'sdpa')."""

    def gpu_retry_env(self, base_env: Mapping[str, str]) -> tuple[dict[str, str], str] | None:
        """Optional escalated retry env after a GPU runtime error; None means plain retry."""
        return None


class AmdRocmAdapter(HardwareAdapter):
    """Linux + AMD ROCm adapter (Radeon 780M / gfx1100 / MIGraphX / render group)."""

    name = "amd-rocm"

    def __init__(
        self,
        *,
        gfx_override: str = AMD_GFX_OVERRIDE,
        serialize_kernel: str = AMD_SERIALIZE_KERNEL,
    ) -> None:
        self.gfx_override = gfx_override
        self.serialize_kernel = serialize_kernel

    def prepare_process_env(
        self,
        env: MutableMapping[str, str],
        *,
        python_bin: Path | None = None,
    ) -> None:
        super().prepare_process_env(env, python_bin=python_bin)
        env["HSA_OVERRIDE_GFX_VERSION"] = self.gfx_override
        env.setdefault("AMD_SERIALIZE_KERNEL", self.serialize_kernel)
        cache_path = env.get(MIGRAPHX_MODEL_CACHE_ENV)
        if cache_path is None:
            cache_path = _default_migraphx_model_cache_path(env)
            env[MIGRAPHX_MODEL_CACHE_ENV] = cache_path
        if cache_path:
            Path(cache_path).expanduser().mkdir(parents=True, exist_ok=True)

    def maybe_reexec(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not sys.platform.startswith("linux"):
            return
        from .amd_cli import reexec_with_render_group_if_needed

        reexec_with_render_group_if_needed(argv, env=env)

    def dual_asr_env(self, base_env: Mapping[str, str]) -> dict[str, str]:
        env = dict(base_env)
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", self.gfx_override)
        return env

    def dual_asr_attn_implementation(self) -> str:
        # ROCm 7.2 SDPA/Flash attention triggers sporadic accuracy/kernel bugs on Whisper decoder.
        return "eager"

    def gpu_retry_env(self, base_env: Mapping[str, str]) -> tuple[dict[str, str], str] | None:
        retry_env = dict(base_env)
        retry_env["AMD_SERIALIZE_KERNEL"] = "3"
        return retry_env, "AMD_SERIALIZE_KERNEL=3"


class NvidiaCudaAdapter(HardwareAdapter):
    """Windows / Linux + NVIDIA CUDA adapter (zero ROCm/AMD env pollution)."""

    name = "nvidia-cuda"

    def dual_asr_attn_implementation(self) -> str:
        return "sdpa"


class CpuAdapter(HardwareAdapter):
    """Cross-platform CPU-only fallback adapter."""

    name = "cpu"

    def dual_asr_attn_implementation(self) -> str:
        return "eager"


def detect_hardware_profile(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    kfd_exists: bool | None = None,
    nvidia_smi_path: str | None = None,
) -> str:
    """Auto-detect accelerator profile without heavy torch imports."""
    plat = (platform_name or sys.platform).lower()
    source_env = env if env is not None else os.environ

    explicit = (source_env.get("WHISPERJAV_DEVICE_PROFILE") or "").strip().lower()
    if explicit in ("amd-rocm", "rocm", "amd"):
        return "amd-rocm"
    if explicit in ("nvidia-cuda", "cuda", "nvidia"):
        return "nvidia-cuda"
    if explicit == "cpu":
        return "cpu"

    if plat.startswith("linux"):
        has_kfd = Path("/dev/kfd").exists() if kfd_exists is None else kfd_exists
        if has_kfd or source_env.get("HSA_OVERRIDE_GFX_VERSION") or source_env.get("ROCM_HOME"):
            return "amd-rocm"

    smi = shutil.which("nvidia-smi") if nvidia_smi_path is None else nvidia_smi_path
    if smi or source_env.get("CUDA_VISIBLE_DEVICES"):
        return "nvidia-cuda"

    return "cpu"


def resolve_hardware_adapter(
    profile: str = "auto",
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    kfd_exists: bool | None = None,
    nvidia_smi_path: str | None = None,
) -> HardwareAdapter:
    """Instantiate the appropriate platform/GPU HardwareAdapter."""
    norm = (profile or "auto").strip().lower()
    if norm == "auto":
        norm = detect_hardware_profile(
            platform_name=platform_name,
            env=env,
            kfd_exists=kfd_exists,
            nvidia_smi_path=nvidia_smi_path,
        )
    if norm in ("amd-rocm", "rocm", "amd"):
        return AmdRocmAdapter()
    if norm in ("nvidia-cuda", "cuda", "nvidia"):
        return NvidiaCudaAdapter()
    if norm == "cpu":
        return CpuAdapter()
    raise ValueError(f"Unsupported device profile: {profile!r} (expected auto|amd-rocm|cuda|cpu)")
