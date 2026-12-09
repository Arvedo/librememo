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


def detect_hw_main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Detect local hardware & print optimal LibreMemo V2 contributor setup.")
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
    else:
        hp = detect_hardware()

    if args.json:
        print(json.dumps(asdict(hp), indent=2))
        return 0

    print("=== LibreMemo V2 Hardware Recommendation ===")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(detect_hw_main(sys.argv[1:]))
