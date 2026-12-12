#!/usr/bin/env python3
"""Hardware detection & contributor profile recommender for LibreMemo V2."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Optional, Tuple


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    gpu_name: str
    vram_gb: float
    compute_cap: str
    ram_gb: float
    is_jetson: bool
    is_apple_silicon: bool
    profile: str
    engine: str
    model_repo: str
    model_file: str
    ctx_size: Optional[int]
    tier: str
    workers: int
    batch_packages: int
    docker_image: str
    notes: str


def _parse_nvidia_smi() -> Tuple[str, float, str]:
    if not shutil.which("nvidia-smi"):
        return "", 0.0, ""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return "", 0.0, ""
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if len(parts) > 0 else ""
        mem_str = parts[1].split()[0] if len(parts) > 1 else "0"
        vram_gb = round(float(mem_str) / 1024.0, 2) if mem_str.replace(".", "", 1).isdigit() else 0.0
        cc = parts[2] if len(parts) > 2 else ""
        return name, vram_gb, cc
    except Exception:
        return "", 0.0, ""


def _detect_ram_gb() -> float:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(raw) / (1024**3), 1)
        if sys_name == "Linux":
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("MemTotal:"):
                        kb = int(ln.split()[1])
                        return round(kb / (1024**2), 1)
        if sys_name == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 1)
    except Exception:
        pass
    return 0.0


def recommend_profile(
    *,
    gpu_name: str,
    vram_gb: float,
    compute_cap: str,
    ram_gb: float,
    is_jetson: bool = False,
    is_apple_silicon: bool = False,
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
) -> HardwareProfile:
    """Map detected hardware to a verified non-OOM engine, model, context, and tier.

    Key invariant:
      - NVFP4 weights are ~17.67 GB -> NEVER recommend vLLM NVFP4 on <= 18 GB VRAM GPUs
        (e.g. RTX 4080 SUPER 16 GB, RTX 5060 Ti 16 GB, Colab T4 15 GB). Route them cleanly
        to llama.cpp GGUF Q4_K_M with MoE expert CPU offload (`-ot ".ffn_.*_exps.=CPU"`).
      - High-memory nodes (>= 40 GB unified/VRAM) always use `--tier longctx_first`.
      - Smaller VRAM nodes (<= 24 GB) strictly use `--tier standard` (zero prompt truncation).
    """
    os_s = os_name or platform.system()
    arch_s = arch or platform.machine()
    cc_maj = 0
    if compute_cap and "." in compute_cap:
        try:
            cc_maj = int(compute_cap.split(".")[0])
        except ValueError:
            cc_maj = 0

    gguf_repo = "arvedo/Hy-Memory-30B-A3B-LibreChat-GGUF"
    gguf_file = "Hy-Memory-30B-A3B-LibreChat-v2-b4-Q4_K_M.gguf"
    nvfp4_repo = "arvedo/Hy-Memory-30B-A3B-LibreChat-NVFP4"
    mlx_repo = "arvedo/Hy-Memory-30B-A3B-LibreChat-MLX-4bit"

    if is_apple_silicon:
        if ram_gb >= 48.0:
            return HardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
                vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
                is_jetson=False, is_apple_silicon=True,
                profile="mac_large", engine="mlx_lm.server (or llama-server Metal)",
                model_repo=mlx_repo, model_file="", ctx_size=131072,
                tier="longctx_first", workers=4, batch_packages=2,
                docker_image="native (bash scripts/mac_m4_contribute.sh)",
                notes=">= 48 GB Unified RAM drains longctx/ @ 131k natively via Metal.",
            )
        if ram_gb >= 24.0:
            return HardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
                vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
                is_jetson=False, is_apple_silicon=True,
                profile="mac_mid", engine="mlx_lm.server (or llama-server Metal)",
                model_repo=mlx_repo, model_file="", ctx_size=32768,
                tier="standard", workers=2, batch_packages=1,
                docker_image="native (bash scripts/mac_m4_contribute.sh)",
                notes="24-32 GB Unified RAM runs standard/ packages @ 32k cleanly via Metal.",
            )
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
            vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=True,
            profile="unsupported", engine="none", model_repo="", model_file="",
            ctx_size=None, tier="standard", workers=1, batch_packages=1,
            docker_image="",
            notes="Needs >= 24 GB Unified RAM to hold the ~17-18 GB 30B-A3B teacher + KV cache.",
        )

    if is_jetson:
        if ram_gb >= 48.0:
            return HardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "NVIDIA Jetson Orin/Thor",
                vram_gb=ram_gb, compute_cap=compute_cap or "8.7", ram_gb=ram_gb,
                is_jetson=True, is_apple_silicon=False,
                profile="jetson", engine="vllm (dusty-nv/jetson-containers FP4 Marlin) or llama-server",
                model_repo=nvfp4_repo, model_file="", ctx_size=131072,
                tier="longctx_first", workers=8, batch_packages=2,
                docker_image="ghcr.io/arvedo/librememo-jetson:latest",
                notes="64+ GB Jetson Orin/Thor drains longctx/ @ 131k using dusty-nv/jetson-containers.",
            )
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name or "NVIDIA Jetson",
            vram_gb=ram_gb, compute_cap=compute_cap or "8.7", ram_gb=ram_gb,
            is_jetson=True, is_apple_silicon=False,
            profile="jetson_small", engine="llama-server (dusty-nv/jetson-containers)",
            model_repo=gguf_repo, model_file=gguf_file, ctx_size=32768,
            tier="standard", workers=2, batch_packages=1,
            docker_image="ghcr.io/arvedo/librememo-jetson-llamacpp:latest",
            notes="24-32 GB Jetson runs standard/ @ 32k via GGUF Q4_K_M.",
        )

    # Discrete / Datacenter NVIDIA GPUs
    if vram_gb >= 75.0:
        is_bw = cc_maj >= 10
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="blackwell" if is_bw else "h100",
            engine="vllm (CUTLASS NVFP4)" if is_bw else "vllm (FP4 Marlin + FP8 KV)",
            model_repo=nvfp4_repo, model_file="", ctx_size=None,
            tier="longctx_first", workers=96 if is_bw else 64, batch_packages=15,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="80+ GB GPU runs full native 262,144 context (omit --max-model-len) and drains longctx/ first.",
        )

    if vram_gb >= 38.0:
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="a100", engine="vllm (FP4 Marlin + FP8 KV)",
            model_repo=nvfp4_repo, model_file="", ctx_size=None,
            tier="longctx_first", workers=48, batch_packages=10,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="40+ GB GPU runs native 262,144 context and drains longctx/ first.",
        )

    if vram_gb >= 29.0 and cc_maj >= 10:
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="5090", engine="vllm (Blackwell CUTLASS NVFP4 + FP8 KV)",
            model_repo=nvfp4_repo, model_file="", ctx_size=220000 if os_s == "Windows" else None,
            tier="longctx_first", workers=32, batch_packages=10,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="32 GB Blackwell runs native 262k on Linux (--kv-cache-memory 13938714215) or 220k on WSL2.",
        )

    if vram_gb >= 21.5:
        is_l4 = "l4" in gpu_name.lower()
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="l4" if is_l4 else "4090",
            engine="vllm (FP4 Marlin + FP8 KV)" if cc_maj >= 8 else "llama-server (GGUF Q4_K_M)",
            model_repo=nvfp4_repo if cc_maj >= 8 else gguf_repo,
            model_file="" if cc_maj >= 8 else gguf_file,
            ctx_size=32768, tier="standard",
            workers=24 if cc_maj >= 8 else 8,
            batch_packages=1 if is_l4 else 5,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest" if cc_maj >= 8 else "ghcr.io/arvedo/librememo-llamacpp:latest",
            notes="22-24 GB VRAM fits ~17.7 GB NVFP4 weights + FP8 KV cache @ 32k for standard/ packages (zero truncation).",
        )

    if vram_gb >= 12.0:
        # Critical fix: 16 GB GPUs (RTX 4080 SUPER, 5060 Ti 16 GB, T4 15 GB) CANNOT fit 17.67 GB NVFP4 in vLLM!
        is_16g_plus_ram = vram_gb >= 15.5 and ram_gb >= 32.0
        return HardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="16gb" if is_16g_plus_ram else "t4",
            engine="llama-server (GGUF Q4_K_M + MoE CPU offload: -ot '.ffn_.*_exps.=CPU')",
            model_repo=gguf_repo, model_file=gguf_file,
            ctx_size=32768 if is_16g_plus_ram else 16384,
            tier="standard",
            workers=2 if is_16g_plus_ram else 1,
            batch_packages=1,
            docker_image="ghcr.io/arvedo/librememo-llamacpp:latest",
            notes=(
                "IMPORTANT: 12-16 GB VRAM cannot load the 17.7 GB NVFP4 checkpoint in vLLM (would OOM). "
                "Use llama.cpp GGUF Q4_K_M with MoE expert CPU offload (-ot '.ffn_.*_exps.=CPU') — "
                "active layers + attention + KV cache stay on GPU while sparse experts stream from system RAM."
            ),
        )

    return HardwareProfile(
        os_name=os_s, arch=arch_s, gpu_name=gpu_name or "None", vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
        is_jetson=False, is_apple_silicon=False,
        profile="cpu_or_colab", engine="Google Colab Notebook (recommended)",
        model_repo="", model_file="", ctx_size=None, tier="standard", workers=1, batch_packages=1,
        docker_image="",
        notes="No >= 12 GB GPU detected locally. Consider the 1-click Google Colab notebook in notebooks/.",
    )


def detect_hardware() -> HardwareProfile:
    """Auto-detect local OS, RAM, Apple Silicon/Jetson/NVIDIA GPU and recommend a Teacher profile."""
    os_name = platform.system()
    arch = platform.machine()
    ram_gb = _detect_ram_gb()
    is_apple = (os_name == "Darwin" and arch in ("arm64", "aarch64"))
    is_jetson = os.path.isfile("/etc/nv_tegra_release")
    if is_apple:
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
        except Exception:
            chip = "Apple Silicon"
        return recommend_profile(
            gpu_name=chip, vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=True, os_name=os_name, arch=arch,
        )
    gpu_name, vram_gb, cc = _parse_nvidia_smi()
    return recommend_profile(
        gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=cc, ram_gb=ram_gb,
        is_jetson=is_jetson, is_apple_silicon=False, os_name=os_name, arch=arch,
    )


def _format_launch_commands(hp: HardwareProfile) -> str:
    if hp.profile == "unsupported" or hp.profile == "cpu_or_colab":
        return f"Note: {hp.notes}"
    if hp.is_apple_silicon:
        return (
            "1-Command Apple Silicon Metal launcher:\n"
            "  HF_TOKEN=hf_... CONTRIBUTOR_NAME=\"Your Name\" bash scripts/mac_m4_contribute.sh"
        )
    if hp.is_jetson:
        return (
            "1-Command Jetson Docker (built on dusty-nv/jetson-containers):\n"
            f"  docker run -d --restart unless-stopped --runtime nvidia \\\n"
            f"    -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE={hp.profile} \\\n"
            f"    -v librememo_cache:/cache {hp.docker_image}"
        )
    if hp.profile in ("16gb", "t4"):
        return (
            "Option A — Prebuilt Docker (recommended, zero build):\n"
            f"  docker run -d --restart unless-stopped --gpus all \\\n"
            f"    -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE={hp.profile} \\\n"
            f"    -v librememo_cache:/cache {hp.docker_image}\n\n"
            "Option B — Native llama.cpp (Windows / Linux):\n"
            f"  llama-server -hf {hp.model_repo}:{hp.model_file} \\\n"
            f"    --jinja -fa on -ngl 99 --kv-unified -ot \".ffn_.*_exps.=CPU\" \\\n"
            f"    -c {hp.ctx_size} -ctk q8_0 -ctv q8_0 -np {hp.workers} --alias hy-memory-v2-clean --port 8000\n"
            f"  librememo-contribute --api-url http://127.0.0.1:8000/v1/chat/completions \\\n"
            f"    --model hy-memory-v2-clean --tier {hp.tier} --workers {hp.workers} \\\n"
            f"    --batch-packages {hp.batch_packages} --hardware \"{hp.gpu_name}\" --quant-format GGUF-Q4_K_M --resume"
        )
    return (
        "Option A — Prebuilt Docker (recommended, zero build):\n"
        f"  docker run -d --restart unless-stopped --gpus all \\\n"
        f"    -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE={hp.profile} \\\n"
        f"    -v librememo_cache:/cache {hp.docker_image}"
    )


@dataclass
class EnrichHardwareProfile:
    os_name: str
    arch: str
    gpu_name: str
    vram_gb: float
    compute_cap: str
    ram_gb: float
    is_jetson: bool
    is_apple_silicon: bool
    profile: str
    backend: str
    engine: str
    model_repo: str
    model_file: str
    ctx_size: Optional[int]
    max_output_tokens: int
    tier: str
    workers: int
    batch_units: int
    docker_image: str
    notes: str


def recommend_enrich_profile(
    *,
    gpu_name: str,
    vram_gb: float,
    compute_cap: str,
    ram_gb: float,
    is_jetson: bool = False,
    is_apple_silicon: bool = False,
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
) -> EnrichHardwareProfile:
    """Map detected hardware to a verified non-OOM Wave-8B enrichment setup.

    Strictly uses permissive open-weight models (`Apache-2.0` / `MIT`):
      - Primary: `Qwen/Qwen4-35B-A3B` (FP8, NVFP4-PLE disk offload, MLX 4-bit, GGUF, or OpenRouter)
      - Secondary: `deepseek-ai/DeepSeek-V4.1-Flash` (`deepseek/deepseek-v4.1-flash-1017` on OpenRouter)
    Uses 131k-safe loop-guard ceilings (`--max-output-tokens 24576`, enricher server ctx `40960`–`65536`);
    full upstream transcripts up to 115k remain verbatim in Python outside the enricher prompt.
    """
    os_s = os_name or platform.system()
    arch_s = arch or platform.machine()
    cc_maj = 0
    if compute_cap and "." in compute_cap:
        try:
            cc_maj = int(compute_cap.split(".")[0])
        except ValueError:
            cc_maj = 0

    fp8_repo = "Qwen/Qwen4-35B-A3B-FP8"
    nvfp4_ple_repo = "primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4"
    mlx_repo = "mlx-community/Qwen4-35B-A3B-4bit-text"
    gguf_repo = "unsloth/Qwen4-35B-A3B-GGUF"
    gguf_file = "UD-Q4_K_M"
    or_model = "qwen/qwen4-35b-a3b"

    if is_apple_silicon:
        if ram_gb >= 64.0:
            return EnrichHardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
                vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
                is_jetson=False, is_apple_silicon=True,
                profile="mac_enrich_large", backend="mlx",
                engine="mlx_lm.server (--max-tokens 24576) or llama-server Metal (-c 65536)",
                model_repo=mlx_repo, model_file="", ctx_size=65536, max_output_tokens=24576,
                tier="balanced", workers=4, batch_units=2,
                docker_image="native (MODE=enrich bash scripts/mac_m4_contribute.sh)",
                notes=">= 64 GB Unified RAM runs Qwen4-35B-A3B 4-bit (29.1 GB) natively via Metal with generous 64k ctx.",
            )
        if ram_gb >= 48.0:
            return EnrichHardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
                vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
                is_jetson=False, is_apple_silicon=True,
                profile="mac_enrich_48gb", backend="mlx",
                engine="mlx_lm.server (--max-tokens 24576) or llama-server Metal (-c 40960)",
                model_repo=mlx_repo, model_file="", ctx_size=40960, max_output_tokens=24576,
                tier="balanced", workers=2, batch_units=2,
                docker_image="native (MODE=enrich bash scripts/mac_m4_contribute.sh)",
                notes="48 GB Unified RAM runs Qwen4-35B-A3B 4-bit (29.1 GB) natively via Metal at 40k ctx.",
            )
        return EnrichHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
            vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=True,
            profile="openrouter", backend="openrouter",
            engine="OpenRouter API (enforce_distillable_text=true, zero local VRAM/RAM)",
            model_repo=or_model, model_file="", ctx_size=1048576, max_output_tokens=24576,
            tier="balanced", workers=12, batch_units=2, docker_image="",
            notes="< 48 GB Unified RAM cannot hold Qwen4-35B-A3B (29.1 GB) comfortably. Use OpenRouter (~$0.35-$0.55 per 1,000 chats).",
        )

    if is_jetson:
        if ram_gb >= 64.0:
            return EnrichHardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "NVIDIA Jetson Orin/Thor",
                vram_gb=ram_gb, compute_cap=compute_cap or "8.7", ram_gb=ram_gb,
                is_jetson=True, is_apple_silicon=False,
                profile="jetson_enrich", backend="vllm",
                engine="vllm (NVFP4-PLE disk offload + FP8 KV) or llama-server (-c 65536)",
                model_repo=nvfp4_ple_repo, model_file="", ctx_size=65536, max_output_tokens=24576,
                tier="balanced", workers=8, batch_units=2,
                docker_image="ghcr.io/arvedo/librememo-jetson:latest",
                notes="64+ GB Jetson runs Qwen4-35B-A3B NVFP4-PLE (24.6 GB GPU + 10.7 GB NVMe PLE) at 64k ctx.",
            )
        return EnrichHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name or "NVIDIA Jetson",
            vram_gb=ram_gb, compute_cap=compute_cap or "8.7", ram_gb=ram_gb,
            is_jetson=True, is_apple_silicon=False,
            profile="openrouter", backend="openrouter",
            engine="OpenRouter API (enforce_distillable_text=true, zero local VRAM)",
            model_repo=or_model, model_file="", ctx_size=1048576, max_output_tokens=24576,
            tier="balanced", workers=12, batch_units=2, docker_image="",
            notes="< 64 GB Jetson: run zero-GPU OpenRouter enrichment (~$0.35-$0.55 per 1,000 chats).",
        )

    if vram_gb >= 48.0:
        return EnrichHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="enrich_fp8", backend="vllm",
            engine="vllm / SGLang (FP8 + FP8 KV, text-only)",
            model_repo=fp8_repo, model_file="", ctx_size=65536, max_output_tokens=24576,
            tier="balanced", workers=24 if vram_gb >= 75.0 else 14, batch_units=4 if vram_gb >= 75.0 else 2,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes=">= 48 GB VRAM runs Qwen/Qwen4-35B-A3B-FP8 (39.7 GB GPU + 20.5 GB host N-gram table) cleanly at 65536 ctx.",
        )

    if vram_gb >= 31.0 and cc_maj >= 8:
        return EnrichHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=False,
            profile="enrich_nvfp4_ple", backend="vllm",
            engine="vllm (NVFP4 + NVMe PLE disk offload + FP8 KV, text-only)",
            model_repo=nvfp4_ple_repo, model_file="", ctx_size=40960, max_output_tokens=24576,
            tier="balanced", workers=12, batch_units=2,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="32-40 GB VRAM runs primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4 (24.6 GB GPU + 10.7 GB NVMe PLE) cleanly at 40960 ctx.",
        )

    opt_gguf_note = (
        f" Optional local fallback (>= 48 GB RAM detected): llama-server -hf {gguf_repo}:{gguf_file} -c 40960."
        if (vram_gb >= 15.5 and ram_gb >= 48.0)
        else ""
    )
    return EnrichHardwareProfile(
        os_name=os_s, arch=arch_s, gpu_name=gpu_name or "None", vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
        is_jetson=False, is_apple_silicon=False,
        profile="openrouter", backend="openrouter",
        engine="OpenRouter API (enforce_distillable_text=true, zero local VRAM)",
        model_repo=or_model, model_file="", ctx_size=1048576, max_output_tokens=24576,
        tier="balanced", workers=12, batch_units=2, docker_image="",
        notes=(
            "Qwen4-35B-A3B weights exceed < 32 GB GPU VRAM; use OpenRouter qwen/qwen4-35b-a3b "
            "(~$0.35-$0.55 per 1,000 chats) or deepseek/deepseek-v4.1-flash-1017 with zero GPU needed."
            + opt_gguf_note
        ),
    )


def _format_enrich_launch_commands(ep: EnrichHardwareProfile) -> str:
    if ep.backend == "openrouter":
        lines = [
            "1-Command OpenRouter Enrichment (zero GPU required, ~$0.35-$0.55 per 1,000 chats):",
            "  HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich \\",
            f"    --backend openrouter --model {ep.model_repo} --max-usd 5.0 \\",
            f"    --workers {ep.workers} --batch-units {ep.batch_units} --contributor-name \"Your Name\"",
            "",
            "  # Or MIT secondary model (DeepSeek-V4.1-Flash):",
            "  HF_TOKEN=hf_... OPENROUTER_API_KEY=sk-or-... librememo-enrich \\",
            "    --backend openrouter --model deepseek/deepseek-v4.1-flash-1017 --max-usd 5.0 \\",
            f"    --workers {ep.workers} --batch-units {ep.batch_units} --contributor-name \"Your Name\"",
        ]
        if ep.vram_gb >= 15.5 and ep.ram_gb >= 48.0:
            lines.extend([
                "",
                "Optional Local GGUF Fallback (llama-server + MoE CPU offload):",
                "  llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --jinja -fa on -ngl 99 \\",
                "    --kv-unified -ot \".ffn_.*_exps.=CPU\" -c 40960 -ctk q8_0 -ctv q8_0 -np 2 \\",
                "    --alias qwen4-35b-a3b --port 8000",
                "  HF_TOKEN=hf_... librememo-enrich --api-url http://127.0.0.1:8000/v1/chat/completions \\",
                "    --model qwen4-35b-a3b --workers 2 --batch-units 1 --contributor-name \"Your Name\"",
            ])
        return "\n".join(lines)

    if ep.is_apple_silicon:
        return (
            "Option A — 1-Command Apple Silicon Metal Enricher:\n"
            "  MODE=enrich HF_TOKEN=hf_... CONTRIBUTOR_NAME=\"Your Name\" bash scripts/mac_m4_contribute.sh\n\n"
            "Option B — Native mlx_lm.server (passes --max-tokens 24576 to avoid 512-tok default):\n"
            f"  python3 -m mlx_lm.server --model {ep.model_repo} --max-tokens {ep.max_output_tokens} --host 127.0.0.1 --port 8000\n"
            "  HF_TOKEN=hf_... librememo-enrich --api-url http://127.0.0.1:8000/v1/chat/completions \\\n"
            f"    --model {ep.model_repo} --workers {ep.workers} --batch-units {ep.batch_units} --contributor-name \"Your Name\"\n\n"
            "Option C — Native llama-server Metal:\n"
            f"  llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --jinja -fa on -ngl 99 --kv-unified \\\n"
            f"    -c {ep.ctx_size} -ctk q8_0 -ctv q8_0 -np {ep.workers} --alias qwen4-35b-a3b --port 8000"
        )

    if ep.is_jetson:
        return (
            "1-Command Jetson Enricher Docker:\n"
            "  docker run -d --restart unless-stopped --runtime nvidia \\\n"
            "    -e MODE=enrich -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE=jetson \\\n"
            f"    -v librememo_cache:/cache {ep.docker_image}"
        )

    if ep.profile == "enrich_nvfp4_ple":
        return (
            "Option A — Prebuilt Docker (MODE=enrich):\n"
            "  docker run -d --restart unless-stopped --gpus all \\\n"
            "    -e MODE=enrich -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE=5090 \\\n"
            f"    -v librememo_cache:/cache {ep.docker_image}\n\n"
            "Option B — Native vLLM (NVFP4 + NVMe PLE disk offload, 40960 ctx):\n"
            f"  vllm serve {ep.model_repo} \\\n"
            "    --engram-config '{\"disk_offload\": true}' --language-model-only \\\n"
            f"    --max-model-len {ep.ctx_size} --enable-prefix-caching \\\n"
            "    --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \\\n"
            "    --reasoning-parser qwen4 --trust-remote-code --served-model-name qwen4-35b-a3b --port 8000\n"
            "  HF_TOKEN=hf_... librememo-enrich --api-url http://127.0.0.1:8000/v1/chat/completions \\\n"
            f"    --model qwen4-35b-a3b --workers {ep.workers} --batch-units {ep.batch_units} --contributor-name \"Your Name\""
        )

    return (
        "Option A — Prebuilt Docker (MODE=enrich):\n"
        "  docker run -d --restart unless-stopped --gpus all \\\n"
        "    -e MODE=enrich -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -e PROFILE=h100 \\\n"
        f"    -v librememo_cache:/cache {ep.docker_image}\n\n"
        "Option B — Native vLLM (FP8, text-only, 65536 ctx):\n"
        f"  vllm serve {ep.model_repo} \\\n"
        f"    --language-model-only --max-model-len {ep.ctx_size} --enable-prefix-caching \\\n"
        "    --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \\\n"
        "    --reasoning-parser qwen4 --trust-remote-code --served-model-name qwen4-35b-a3b --port 8000\n"
        "  HF_TOKEN=hf_... librememo-enrich --api-url http://127.0.0.1:8000/v1/chat/completions \\\n"
        f"    --model qwen4-35b-a3b --workers {ep.workers} --batch-units {ep.batch_units} --contributor-name \"Your Name\""
    )


@dataclass
class NateHardwareProfile:
    os_name: str
    arch: str
    gpu_name: str
    vram_gb: float
    compute_cap: str
    ram_gb: float
    is_jetson: bool
    is_apple_silicon: bool
    profile: str
    backend: str
    compute_dtype: str
    model_repo: str
    static_weights_gb: float
    max_pack_tokens: int
    docker_image: str
    notes: str


def recommend_nate_profile(
    *,
    gpu_name: str,
    vram_gb: float,
    compute_cap: str,
    ram_gb: float,
    is_jetson: bool = False,
    is_apple_silicon: bool = False,
    os_name: Optional[str] = None,
    arch: Optional[str] = None,
    live_backend_info: Optional[dict] = None,
) -> NateHardwareProfile:
    """Map detected hardware to the optimal `arvedo/nate-judge` backend (`nate-contribute`)."""
    os_s = os_name or platform.system()
    arch_s = arch or platform.machine()
    judge_repo = "arvedo/nate-judge"
    cc_maj, cc_min = 0, 0
    if compute_cap and "." in compute_cap:
        try:
            p0, p1 = compute_cap.split(".", 1)
            cc_maj, cc_min = int(p0), int(p1)
        except ValueError:
            cc_maj, cc_min = 0, 0
    sm = cc_maj * 10 + cc_min

    if live_backend_info and live_backend_info.get("backend"):
        b = str(live_backend_info["backend"])
        return NateHardwareProfile(
            os_name=os_s,
            arch=arch_s,
            gpu_name=str(live_backend_info.get("device_name") or gpu_name or "CPU"),
            vram_gb=float(live_backend_info.get("vram_gb") or vram_gb),
            compute_cap=str(live_backend_info.get("compute_cap") or compute_cap or ("Metal" if is_apple_silicon else "")),
            ram_gb=ram_gb,
            is_jetson=is_jetson,
            is_apple_silicon=is_apple_silicon,
            profile=f"nate_{b}",
            backend=b,
            compute_dtype=str(live_backend_info.get("compute_dtype") or "float32"),
            model_repo=judge_repo,
            static_weights_gb=float(live_backend_info.get("static_weights_gb") or 3.29),
            max_pack_tokens=int(live_backend_info.get("max_pack_tokens") or 4096),
            docker_image="ghcr.io/arvedo/librememo-vllm:latest" if not is_apple_silicon and b != "cpu_fp32" else "",
            notes=f"Auto-selected via librememo.nate_judge.detect_optimal_backend() -> {b}.",
        )

    if is_apple_silicon:
        if ram_gb >= 16.0:
            return NateHardwareProfile(
                os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
                vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
                is_jetson=False, is_apple_silicon=True,
                profile="nate_mps_fp16", backend="mps_fp16", compute_dtype="float16",
                model_repo=judge_repo, static_weights_gb=8.41, max_pack_tokens=4096,
                docker_image="",
                notes="Apple Silicon downloads the single 3.29 GB NVFP4 file and casts E4M3FN scales -> FP16 on CPU before MPS.",
            )
        return NateHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name or "Apple Silicon",
            vram_gb=ram_gb, compute_cap="Metal", ram_gb=ram_gb,
            is_jetson=False, is_apple_silicon=True,
            profile="nate_colab", backend="cpu_fp32", compute_dtype="float32",
            model_repo=judge_repo, static_weights_gb=15.6, max_pack_tokens=2048,
            docker_image="",
            notes="< 16 GB unified RAM: use notebooks/Nate_V3_Colab_Contributor.ipynb on Google Colab T4/L4/A100.",
        )

    if sm >= 100 and vram_gb >= 10.0:
        return NateHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=is_jetson, is_apple_silicon=False,
            profile="nate_nvfp4_sm120", backend="nvfp4_sm120", compute_dtype="bfloat16",
            model_repo=judge_repo, static_weights_gb=3.29, max_pack_tokens=24576,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="Blackwell runs native CUTLASS W4A4 NVFP4 (3.29 GB) + FLA + varlen_attn.",
        )

    if sm in (89, 90) and vram_gb >= 10.0:
        return NateHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=is_jetson, is_apple_silicon=False,
            profile="nate_fp8_w8a8", backend="fp8_w8a8", compute_dtype="bfloat16",
            model_repo=judge_repo, static_weights_gb=4.85, max_pack_tokens=24576 if vram_gb >= 15.0 else 12288,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="Ada/Hopper dequants the 3.29 GB NVFP4 weights -> dynamic FP8 (4.85 GB) via torch._scaled_mm.",
        )

    if sm >= 80 and vram_gb >= 15.5:
        return NateHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=is_jetson, is_apple_silicon=False,
            profile="nate_bf16_dequant", backend="bf16_dequant", compute_dtype="bfloat16",
            model_repo=judge_repo, static_weights_gb=8.41, max_pack_tokens=24576 if vram_gb >= 30.0 else 16384,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="Ampere (>= 16 GB) sequentially dequants NVFP4 -> BF16 (8.41 GB) with FLA + varlen_attn.",
        )

    if sm >= 70 and vram_gb >= 8.0:
        return NateHardwareProfile(
            os_name=os_s, arch=arch_s, gpu_name=gpu_name, vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
            is_jetson=is_jetson, is_apple_silicon=False,
            profile="nate_w4a16_streaming", backend="w4a16_streaming",
            compute_dtype="bfloat16" if sm >= 80 else "float16",
            model_repo=judge_repo, static_weights_gb=3.29, max_pack_tokens=8192 if vram_gb >= 14.0 else 4096,
            docker_image="ghcr.io/arvedo/librememo-vllm:latest",
            notes="Turing/12 GB keeps packed W4A16 weights in VRAM (3.29 GB) and dequants layer-by-layer on-the-fly.",
        )

    return NateHardwareProfile(
        os_name=os_s, arch=arch_s, gpu_name=gpu_name or "None", vram_gb=vram_gb, compute_cap=compute_cap, ram_gb=ram_gb,
        is_jetson=is_jetson, is_apple_silicon=False,
        profile="nate_cpu_or_colab", backend="cpu_fp32", compute_dtype="float32",
        model_repo=judge_repo, static_weights_gb=15.6, max_pack_tokens=2048,
        docker_image="",
        notes="No >= 8 GB GPU detected locally. Open notebooks/Nate_V3_Colab_Contributor.ipynb on Google Colab (T4/L4/A100).",
    )


def _format_nate_launch_commands(np_prof: NateHardwareProfile) -> str:
    if np_prof.profile in ("nate_cpu_or_colab", "nate_colab"):
        return (
            "Recommended — 1-Click Google Colab (T4 / L4 / A100):\n"
            "  notebooks/Nate_V3_Colab_Contributor.ipynb\n\n"
            "Local Dry-Run (Inspect #1 Bottleneck without GPU):\n"
            "  nate-contribute --dry-run"
        )
    lines = [
        "1-Command Nate-V3 Curation (no local server required; auto-downloads 3.29 GB arvedo/nate-judge):",
        f"  HF_TOKEN=hf_... nate-contribute --backend {np_prof.backend} --max-pack-tokens {np_prof.max_pack_tokens} --contributor-name \"Your Name\"",
    ]
    if np_prof.docker_image:
        lines.extend([
            "",
            "Or via Docker:",
            f"  docker run -d --restart unless-stopped --gpus all -e MODE=nate -e HF_TOKEN=hf_... -e CONTRIBUTOR_NAME=\"Your Name\" -v librememo_cache:/cache {np_prof.docker_image}",
        ])
    return "\n".join(lines)


def detect_hw_main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for `librememo-detect-hw`."""
    ap = argparse.ArgumentParser(description="Detect local hardware & print optimal LibreMemo V2 contributor setup.")
    ap.add_argument("--mode", choices=["teacher", "enrich", "nate", "both", "all"], default="both", help="Show Teacher, Enricher, Nate-V3, both, or all recommendations")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    ap.add_argument(
        "--mock-gpu",
        type=str,
        default="",
        help="Simulate NVIDIA GPU detection: 'Name,VRAM_MiB,ComputeCap[,RAM_GB]' (useful for testing/CI)",
    )
    args = ap.parse_args(argv)

    if args.mock_gpu:
        parts = [p.strip() for p in args.mock_gpu.split(",")]
        g_name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else 0.0
        cc = parts[2] if len(parts) > 2 else "8.9"
        ram_gb = float(parts[3]) if len(parts) > 3 else 64.0
        hp = recommend_profile(gpu_name=g_name, vram_gb=vram_gb, compute_cap=cc, ram_gb=ram_gb)
        ep = recommend_enrich_profile(gpu_name=g_name, vram_gb=vram_gb, compute_cap=cc, ram_gb=ram_gb)
        np_prof = recommend_nate_profile(gpu_name=g_name, vram_gb=vram_gb, compute_cap=cc, ram_gb=ram_gb)
    else:
        hp = detect_hardware()
        ep = recommend_enrich_profile(
            gpu_name=hp.gpu_name,
            vram_gb=hp.vram_gb,
            compute_cap=hp.compute_cap,
            ram_gb=hp.ram_gb,
            is_jetson=hp.is_jetson,
            is_apple_silicon=hp.is_apple_silicon,
            os_name=hp.os_name,
            arch=hp.arch,
        )
        live_nate: Optional[dict] = None
        try:
            from librememo.nate_judge import detect_optimal_backend

            live_nate = detect_optimal_backend()
        except Exception:
            live_nate = None
        np_prof = recommend_nate_profile(
            gpu_name=hp.gpu_name,
            vram_gb=hp.vram_gb,
            compute_cap=hp.compute_cap,
            ram_gb=hp.ram_gb,
            is_jetson=hp.is_jetson,
            is_apple_silicon=hp.is_apple_silicon,
            os_name=hp.os_name,
            arch=hp.arch,
            live_backend_info=live_nate,
        )

    if args.json:
        if args.mode == "teacher":
            print(json.dumps(asdict(hp), indent=2))
        elif args.mode == "enrich":
            print(json.dumps(asdict(ep), indent=2))
        elif args.mode == "nate":
            print(json.dumps(asdict(np_prof), indent=2))
        elif args.mode == "all":
            payload = dict(asdict(hp))
            payload["enrich"] = asdict(ep)
            payload["nate"] = asdict(np_prof)
            print(json.dumps(payload, indent=2))
        else:
            payload = dict(asdict(hp))
            payload["enrich"] = asdict(ep)
            print(json.dumps(payload, indent=2))
        return 0

    if args.mode in ("teacher", "both", "all"):
        print("=== LibreMemo V2 Hardware Recommendation (Teacher: librememo-contribute) ===")
        print(f"OS / Arch      : {hp.os_name} ({hp.arch})")
        print(f"GPU            : {hp.gpu_name or 'None'} ({hp.vram_gb:.1f} GB VRAM, CC={hp.compute_cap or 'N/A'})")
        print(f"System RAM     : {hp.ram_gb:.1f} GB")
        print(f"Profile        : {hp.profile}")
        print(f"Engine         : {hp.engine}")
        print(f"Model          : {hp.model_repo}" + (f":{hp.model_file}" if hp.model_file else ""))
        print(f"Context        : {hp.ctx_size or '262144 (native, omit --max-model-len)'}")
        print(f"Worker Flags   : --tier {hp.tier} --workers {hp.workers} --batch-packages {hp.batch_packages}")
        print(f"Notes          : {hp.notes}")
        print()
        print(_format_launch_commands(hp))

    if args.mode in ("both", "all"):
        print()
        print("=" * 72)
        print()

    if args.mode in ("enrich", "both", "all"):
        print("=== LibreMemo V2 Hardware Recommendation (Wave-8B Enricher: librememo-enrich) ===")
        print(f"OS / Arch      : {ep.os_name} ({ep.arch})")
        print(f"GPU            : {ep.gpu_name or 'None'} ({ep.vram_gb:.1f} GB VRAM, CC={ep.compute_cap or 'N/A'})")
        print(f"System RAM     : {ep.ram_gb:.1f} GB")
        print(f"Profile        : {ep.profile} (backend={ep.backend})")
        print(f"Engine         : {ep.engine}")
        print(f"Model          : {ep.model_repo}" + (f":{ep.model_file}" if ep.model_file else ""))
        print(f"Context / Out  : ctx={ep.ctx_size} | --max-output-tokens {ep.max_output_tokens} (loop guard; 0=omit)")
        print(f"Enricher Flags : --tier {ep.tier} --workers {ep.workers} --batch-units {ep.batch_units}")
        print("License Rule   : Apache-2.0 / MIT open-weight models only (NO closed-source, NO Qwen3.8-Flash-Next)")
        print(f"Notes          : {ep.notes}")
        print()
        print(_format_enrich_launch_commands(ep))

    if args.mode == "all":
        print()
        print("=" * 72)
        print()

    if args.mode in ("nate", "all"):
        print("=== Nate-V3 Base Corpus Curation (Quality Judge: nate-contribute) ===")
        print(f"OS / Arch      : {np_prof.os_name} ({np_prof.arch})")
        print(f"GPU            : {np_prof.gpu_name or 'None'} ({np_prof.vram_gb:.1f} GB VRAM, CC={np_prof.compute_cap or 'N/A'})")
        print(f"System RAM     : {np_prof.ram_gb:.1f} GB")
        print(f"Backend        : {np_prof.backend} (dtype={np_prof.compute_dtype}, ~{np_prof.static_weights_gb:.2f} GB VRAM)")
        print(f"Model          : {np_prof.model_repo} (single 3.29 GB NVFP4 download)")
        print(f"Pack Budget    : --max-pack-tokens {np_prof.max_pack_tokens}")
        print(f"Notes          : {np_prof.notes}")
        print()
        print(_format_nate_launch_commands(np_prof))
    return 0


if __name__ == "__main__":
    raise SystemExit(detect_hw_main(sys.argv[1:]))
