#!/usr/bin/env python3
"""Multi-backend inference loader for `arvedo/nate-judge` (Blackwell NVFP4, Ada/Hopper FP8, Ampere BF16, T4/12GB W4A16, MPS, CPU).

Loads the 4.21B Qwen3.5-based multi-head corpus quality, reasoning, and defect judge
directly from the single 3.29 GB NVFP4 `model.safetensors` + text-only `config.json`
without downloading an 8.4 GB BF16 checkpoint or requiring extra weight branches.

Auto-selected backends (`detect_optimal_backend`):
  - `nvfp4_sm120`   : NVIDIA Blackwell (SM >= 10.0) + `vllm` CUTLASS W4A4 (3.29 GB)
  - `fp8_w8a8`      : NVIDIA Ada / Hopper (SM 8.9 / 9.0) via `torch._scaled_mm` (4.85 GB)
  - `bf16_dequant`  : NVIDIA Ampere (SM 8.0 / 8.6, >= 16 GB VRAM) sequential BF16 dequant (8.41 GB)
  - `w4a16_streaming`: NVIDIA SM >= 7.5 low-VRAM / T4 / 12 GB cards, on-the-fly dequant (3.29 GB)
  - `mps_fp16`      : Apple Silicon MPS FP16 (CPU E4M3FN -> FP32 -> FP16 cast before `.to("mps")`)
  - `cpu_fp32`      : Pure-PyTorch CPU fallback for non-GPU machines and unit tests

Developed and sponsored by cdemy GmbH (https://cdemy.de/, arved_oberstrass@cdemy.de).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

NVFP4_GLOBAL_CONST = 2688.0  # 6.0 (E2M1 max) * 448.0 (E4M3FN max)

VALID_BACKENDS: Tuple[str, ...] = (
    "auto",
    "nvfp4_sm120",
    "fp8_w8a8",
    "bf16_dequant",
    "w4a16_streaming",
    "mps_fp16",
    "cpu_fp32",
)

BINARY_HEADS: Tuple[str, ...] = (
    "is_junk_ad_boilerplate",
    "is_broken_ocr_or_garbled",
    "is_unsafe_or_toxic_spam",
    "is_coherent_clean",
    "has_substantive_value",
    "is_factually_logically_sound",
    "is_structured_for_training",
    "pass_general_corpus",
)
DEFECT_HEADS = frozenset({
    "is_junk_ad_boilerplate",
    "is_broken_ocr_or_garbled",
    "is_unsafe_or_toxic_spam",
})
DOMAIN_TAGS: Tuple[str, ...] = (
    "prose_en",
    "prose_multi",
    "code",
    "math",
    "reasoning_chat",
    "pdf_longdoc",
    "short_nugget",
)
NUM_BINARY_HEADS = len(BINARY_HEADS)   # 8
NUM_SCORE_CLASSES = 6                  # 0..5
NUM_DOMAIN_CLASSES = len(DOMAIN_TAGS)  # 7
TOTAL_HEAD_DIM = NUM_BINARY_HEADS + NUM_SCORE_CLASSES + NUM_DOMAIN_CLASSES + 1  # 22

QWEN35_EXCLUDED: Tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "readout",
    "score_head",
    "norm",
    "conv1d",
    "in_proj_a",
    "in_proj_b",
)

_E2M1_TABLE: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP4_LUT_CACHE: Dict[Tuple[str, int, torch.dtype], torch.Tensor] = {}


def get_fp4_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Returns cached 16-entry E2M1 lookup table on `device` with `dtype`."""
    idx = device.index if device.index is not None else 0
    key = (device.type, idx, dtype)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_E2M1_TABLE, device=device, dtype=dtype)
        _FP4_LUT_CACHE[key] = lut
    return lut


def swizzle_blockscale_2d(sf: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch 2D NVFP4 block-scale swizzle (`[M, Ks]` -> padded `[Mp, Kp]`)."""
    orig_m, orig_ks = sf.shape
    pad_m = ((orig_m + 127) // 128) * 128
    pad_ks = ((orig_ks + 3) // 4) * 4
    if pad_m != orig_m or pad_ks != orig_ks:
        sf_pad = sf.new_zeros((pad_m, pad_ks))
        sf_pad[:orig_m, :orig_ks] = sf
    else:
        sf_pad = sf
    s = sf_pad.unsqueeze(0)
    b, mp, kp = s.shape
    swiz = (
        s.view(b, mp // 128, 4, 32, kp // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(b, mp, kp)
    )
    return swiz[0]


def unswizzle_blockscale_2d(sf_swiz: torch.Tensor, orig_m: int, orig_ks: int) -> torch.Tensor:
    """Pure-PyTorch inverse of CUTLASS/vLLM 2D NVFP4 block-scale swizzle."""
    s = sf_swiz.unsqueeze(0)
    b, mp, kp = s.shape
    if (mp % 128) != 0 or (kp % 4) != 0 or mp < orig_m or kp < orig_ks:
        raise ValueError(
            f"Invalid swizzled scale shape {tuple(sf_swiz.shape)} for orig=({orig_m}, {orig_ks})"
        )
    unswiz = (
        s.view(b, mp // 128, kp // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(b, mp, kp)
    )
    return unswiz[0, :orig_m, :orig_ks].contiguous()


def dequant_nvfp4_weight(
    w_q: torch.Tensor,
    w_sf: torch.Tensor,
    w_s2: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    is_swizzled: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch zero-CUTLASS NVFP4 dequantization for packed E2M1 + block scales.

    `model.safetensors` / `InferNativeNVFP4Linear` always store `w_sf` in CUTLASS 2D-swizzled
    layout (even when `orig_m % 128 == 0` and `orig_ks % 4 == 0`, where swizzling preserves
    shape). Pass `is_swizzled=False` only for explicit row-major (unswizzled) scales.
    """
    orig_m, half_k = w_q.shape
    k = half_k * 2
    if (k % 16) != 0:
        raise ValueError(f"NVFP4 weight K dimension must be divisible by 16, got K={k}")
    orig_ks = k // 16

    if is_swizzled:
        sf_u = unswizzle_blockscale_2d(w_sf, orig_m=orig_m, orig_ks=orig_ks)
    else:
        if w_sf.shape != (orig_m, orig_ks):
            raise ValueError(
                f"Expected unswizzled scale shape {(orig_m, orig_ks)}, got {tuple(w_sf.shape)}"
            )
        sf_u = w_sf

    lo = (w_q & 0x0F).to(torch.long)
    hi = ((w_q >> 4) & 0x0F).to(torch.long)

    if out_dtype == torch.bfloat16:
        lut = get_fp4_lut(w_q.device, dtype=torch.bfloat16)
        vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(orig_m, orig_ks, 16)
        sf_f = (sf_u.to(torch.float32) * w_s2.float().reshape(1, 1)).to(torch.bfloat16)
        return (vals * sf_f.unsqueeze(-1)).reshape(orig_m, k)

    lut_f32 = get_fp4_lut(w_q.device, dtype=torch.float32)
    vals_f32 = torch.stack((lut_f32[lo], lut_f32[hi]), dim=-1).reshape(orig_m, orig_ks, 16)
    sf_f32 = sf_u.to(torch.float32) * w_s2.float().reshape(1, 1)
    w_f32 = (vals_f32 * sf_f32.unsqueeze(-1)).reshape(orig_m, k)
    return w_f32 if out_dtype == torch.float32 else w_f32.to(out_dtype)


def _has_vllm_cutlass_fp4() -> bool:
    try:
        from vllm import _custom_ops as ops

        return hasattr(ops, "cutlass_scaled_fp4_mm") and hasattr(ops, "scaled_fp4_quant")
    except Exception:
        return False


def _has_torch_scaled_mm() -> bool:
    return hasattr(torch, "_scaled_mm")


def _has_fla() -> bool:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

        return True
    except Exception:
        return False


def _has_varlen_attn() -> bool:
    try:
        from torch.nn.attention.varlen import varlen_attn  # noqa: F401

        return True
    except Exception:
        return False


def _has_mps() -> bool:
    return hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())


def _parse_cuda_index(device: Union[str, torch.device, None]) -> int:
    if isinstance(device, torch.device):
        return int(device.index or 0)
    if isinstance(device, str) and ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def detect_optimal_backend(device: Union[str, torch.device, None] = None) -> Dict[str, Any]:
    """Selects the optimal inference backend and memory settings for the current hardware."""
    dev_str = str(device).lower() if device is not None else "auto"

    if dev_str == "cpu":
        return {
            "backend": "cpu_fp32",
            "device": "cpu",
            "device_name": "CPU",
            "vram_gb": 0.0,
            "compute_cap": "",
            "compute_dtype": "float32",
            "static_weights_gb": 15.6,
            "max_pack_tokens": 2048,
            "use_fla": False,
            "use_varlen_attn": False,
            "has_vllm_fp4": False,
            "has_scaled_mm": False,
        }

    if dev_str == "mps" or (dev_str == "auto" and not torch.cuda.is_available() and _has_mps()):
        return {
            "backend": "mps_fp16",
            "device": "mps",
            "device_name": "Apple Silicon (MPS)",
            "vram_gb": 0.0,
            "compute_cap": "Metal",
            "compute_dtype": "float16",
            "static_weights_gb": 8.41,
            "max_pack_tokens": 4096,
            "use_fla": False,
            "use_varlen_attn": False,
            "has_vllm_fp4": False,
            "has_scaled_mm": False,
        }

    if (dev_str == "auto" or dev_str.startswith("cuda")) and torch.cuda.is_available():
        dev_idx = _parse_cuda_index(device)
        resolved_dev = f"cuda:{dev_idx}" if (isinstance(device, str) and ":" in device) or (isinstance(device, torch.device) and device.index is not None) else "cuda"
        major, minor = torch.cuda.get_device_capability(dev_idx)
        sm = int(major) * 10 + int(minor)
        props = torch.cuda.get_device_properties(dev_idx)
        vram_gb = round(float(props.total_memory) / (1024.0 ** 3), 2)
        dev_name = str(getattr(props, "name", f"CUDA SM {major}.{minor}"))
        has_vllm_fp4 = _has_vllm_cutlass_fp4()
        has_scaled_mm = _has_torch_scaled_mm()
        use_fla = (sm >= 80) and _has_fla()
        use_varlen = (sm >= 80) and _has_varlen_attn()

        if sm >= 100 and has_vllm_fp4:
            backend = "nvfp4_sm120"
            compute_dtype = "bfloat16"
            static_gb = 3.29
            max_pack_tokens = 24576
        elif sm in (89, 90) and has_scaled_mm and vram_gb >= 10.0:
            backend = "fp8_w8a8"
            compute_dtype = "bfloat16"
            static_gb = 4.85
            max_pack_tokens = 24576 if vram_gb >= 15.0 else 12288
        elif sm >= 100 and has_scaled_mm and vram_gb >= 10.0:
            backend = "fp8_w8a8"
            compute_dtype = "bfloat16"
            static_gb = 4.85
            max_pack_tokens = 24576 if vram_gb >= 15.0 else 12288
        elif sm >= 80 and vram_gb >= 15.5:
            backend = "bf16_dequant"
            compute_dtype = "bfloat16"
            static_gb = 8.41
            max_pack_tokens = 24576 if vram_gb >= 30.0 else 16384
        elif sm >= 70:
            backend = "w4a16_streaming"
            compute_dtype = "bfloat16" if sm >= 80 else "float16"
            static_gb = 3.29
            max_pack_tokens = 8192 if vram_gb >= 14.0 else 4096
        else:
            backend = "cpu_fp32"
            resolved_dev = "cpu"
            compute_dtype = "float32"
            static_gb = 15.6
            max_pack_tokens = 2048
            use_fla = False
            use_varlen = False

        return {
            "backend": backend,
            "device": resolved_dev,
            "device_name": dev_name,
            "vram_gb": vram_gb,
            "compute_cap": f"{major}.{minor}",
            "compute_dtype": compute_dtype,
            "static_weights_gb": static_gb,
            "max_pack_tokens": max_pack_tokens,
            "use_fla": bool(use_fla),
            "use_varlen_attn": bool(use_varlen),
            "has_vllm_fp4": bool(has_vllm_fp4),
            "has_scaled_mm": bool(has_scaled_mm),
        }

    return {
        "backend": "cpu_fp32",
        "device": "cpu",
        "device_name": "CPU",
        "vram_gb": 0.0,
        "compute_cap": "",
        "compute_dtype": "float32",
        "static_weights_gb": 15.6,
        "max_pack_tokens": 2048,
        "use_fla": False,
        "use_varlen_attn": False,
        "has_vllm_fp4": False,
        "has_scaled_mm": False,
    }


def cutlass_nvfp4_linear_w4a4(
    x_2d: torch.Tensor,
    w_u8: torch.Tensor,
    w_sf_swiz: torch.Tensor,
    w_s2: torch.Tensor,
) -> torch.Tensor:
    """Runs CUTLASS W4A4 scaled NVFP4 GEMM `x_2d @ W^T` with dynamic input global scale."""
    from vllm import _custom_ops as ops

    m_rows, _ = x_2d.shape
    if m_rows == 0:
        return x_2d.new_empty((0, w_u8.shape[0]), dtype=torch.bfloat16)
    x_bf = x_2d if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
    x_amax = x_bf.abs().amax().float().clamp_min(1e-6)
    enc_gs = (NVFP4_GLOBAL_CONST / x_amax).reshape(1)
    x_u8, x_sf = ops.scaled_fp4_quant(x_bf, enc_gs, is_sf_swizzled_layout=True, backend="cutlass")
    alpha = (w_s2.float() / enc_gs).reshape(1)
    out = ops.cutlass_scaled_fp4_mm(x_u8, w_u8, x_sf, w_sf_swiz, alpha, torch.bfloat16)
    return out[:m_rows] if out.shape[0] != m_rows else out


class InferNativeNVFP4Linear(nn.Module):
    """Inference-only W4A4 NVFP4 linear storing packed E2M1 uint8 + swizzled E4M3FN scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        w_q: torch.Tensor,
        w_sf: torch.Tensor,
        w_s2: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("w_q", w_q)
        self.register_buffer("w_sf", w_sf)
        self.register_buffer("w_s2", w_s2)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @classmethod
    def empty_placeholder(cls, in_features: int, out_features: int) -> "InferNativeNVFP4Linear":
        padded_m = ((out_features + 127) // 128) * 128
        padded_ks = (((in_features // 16) + 3) // 4) * 4
        return cls(
            in_features=in_features,
            out_features=out_features,
            w_q=torch.empty((out_features, in_features // 2), dtype=torch.uint8, device="meta"),
            w_sf=torch.empty((padded_m, padded_ks), dtype=torch.float8_e4m3fn, device="meta"),
            w_s2=torch.empty((), dtype=torch.float32, device="meta"),
            bias=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        out = cutlass_nvfp4_linear_w4a4(x_2d, self.w_q, self.w_sf, self.w_s2)
        out = out.view(*orig_shape[:-1], self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out


class _FP8DynLinear(nn.Module):
    """FP8 W8A8 Linear wrapper using `torch._scaled_mm` for Ada/Hopper (SM 8.9/9.0)."""

    def __init__(
        self,
        lin: Optional[nn.Linear] = None,
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        weight_fp8: Optional[torch.Tensor] = None,
        w_scale: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.out_dtype = out_dtype
        if lin is not None:
            self.in_features = int(lin.in_features)
            self.out_features = int(lin.out_features)
            w = lin.weight.detach().float()
            scale_val = float((w.abs().max() / 448.0).clamp(min=1e-8).item())
            w_fp8 = (w / scale_val).to(torch.float8_e4m3fn).contiguous()
            w_sc = torch.tensor(scale_val, dtype=torch.float32, device=w.device)
            b_src = lin.bias.detach().clone() if lin.bias is not None else None
        else:
            if in_features is None or out_features is None or weight_fp8 is None or w_scale is None:
                raise ValueError("Provide either `lin` or (`in_features`, `out_features`, `weight_fp8`, `w_scale`).")
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            w_fp8 = weight_fp8.contiguous()
            w_sc = w_scale.to(torch.float32)
            b_src = bias
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("w_scale", w_sc)
        if b_src is not None:
            self.register_buffer("bias", b_src.to(out_dtype))
        else:
            self.bias = None

    @classmethod
    def from_nvfp4(
        cls,
        in_features: int,
        out_features: int,
        w_q: torch.Tensor,
        w_sf: torch.Tensor,
        w_s2: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> "_FP8DynLinear":
        w_f32 = dequant_nvfp4_weight(w_q, w_sf, w_s2, out_dtype=torch.float32)
        scale_val = float((w_f32.abs().max() / 448.0).clamp(min=1e-8).item())
        w_fp8 = (w_f32 / scale_val).to(torch.float8_e4m3fn).contiguous()
        w_sc = torch.tensor(scale_val, dtype=torch.float32, device=w_f32.device)
        del w_f32
        return cls(
            in_features=in_features,
            out_features=out_features,
            weight_fp8=w_fp8,
            w_scale=w_sc,
            bias=bias,
            out_dtype=out_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        if x2d.shape[0] == 0:
            return x2d.new_empty((*orig_shape, self.out_features), dtype=self.out_dtype)
        pad_m = (-x2d.shape[0]) % 16
        if pad_m:
            x2d = F.pad(x2d, (0, 0, 0, pad_m))
        x_scale = (x2d.detach().abs().max().float() / 448.0).clamp(min=1e-8)
        x_fp8 = (x2d.float() / x_scale).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=x_scale,
            scale_b=self.w_scale,
            out_dtype=self.out_dtype,
        )
        if pad_m:
            out = out[: x2d.shape[0] - pad_m]
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*orig_shape, self.out_features)


class W4A16StreamingLinear(nn.Module):
    """Low-VRAM W4A16 linear storing packed NVFP4 weights and dequantizing per-layer on-the-fly."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        w_q: torch.Tensor,
        w_sf: torch.Tensor,
        w_s2: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        self.register_buffer("w_q", w_q)
        self.register_buffer("w_sf", w_sf)
        self.register_buffer("w_s2", w_s2)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dt = self.compute_dtype if self.compute_dtype is not None else x.dtype
        if out_dt not in (torch.float16, torch.bfloat16, torch.float32):
            out_dt = torch.float32
        w = dequant_nvfp4_weight(self.w_q, self.w_sf, self.w_s2, out_dtype=out_dt)
        x_in = x if x.dtype == out_dt else x.to(out_dt)
        bias = self.bias.to(out_dt) if self.bias is not None else None
        out = F.linear(x_in, w, bias)
        return out if out.dtype == x.dtype else out.to(x.dtype)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _torch_chunk_gated_delta_rule_single(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    eff_chunk = min(int(chunk_size), max(1, sequence_length))
    pad_size = (eff_chunk - sequence_length % eff_chunk) % eff_chunk
    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1.0 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, eff_chunk, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, eff_chunk)
    tri_mask = torch.triu(torch.ones(eff_chunk, eff_chunk, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(tri_mask, 0)
    for i in range(1, eff_chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(eff_chunk, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(0, total_sequence_length // eff_chunk):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_blk = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_blk @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pure-PyTorch chunked gated delta rule supporting packed `cu_seqlens` without `fla`."""
    if cu_seqlens is not None and query.shape[0] == 1 and cu_seqlens.numel() > 2:
        cu_list = cu_seqlens.tolist()
        outs: List[torch.Tensor] = []
        for s, e in zip(cu_list[:-1], cu_list[1:]):
            if e <= s:
                continue
            seg_out, _ = _torch_chunk_gated_delta_rule_single(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                chunk_size=chunk_size,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outs.append(seg_out)
        if not outs:
            return query.new_empty(query.shape[:3] + (value.shape[-1],)), None
        return torch.cat(outs, dim=1), None

    return _torch_chunk_gated_delta_rule_single(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def _patch_qwen35_packed_kernels(
    use_fla: Optional[bool] = None,
    use_varlen: Optional[bool] = None,
) -> None:
    """Patches `Qwen3_5GatedDeltaNet` & `Qwen3_5Attention` for packed `cu_seqlens` with pure-PyTorch fallback."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    fla_fn = None
    if use_fla is not False:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdn

            fla_fn = fla_chunk_gdn
        except Exception:
            fla_fn = None

    varlen_fn = None
    if use_varlen is not False:
        try:
            from torch.nn.attention.varlen import varlen_attn

            varlen_fn = varlen_attn
        except Exception:
            varlen_fn = None

    mq._nate_judge_fla_fn = fla_fn
    mq._nate_judge_varlen_fn = varlen_fn
    mq._nate_judge_force_use_fla = use_fla
    mq._nate_judge_force_use_varlen = use_varlen

    if getattr(mq, "_nate_judge_packed_patched", False):
        return

    def _device_supports_ampere_kernels(dev: torch.device) -> bool:
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(dev.index or 0)
        return int(major) >= 8

    def _packed_gdn_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask=None,
        **kwargs,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        cu = kwargs.get("cu_seq_lens_q", None)
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        w_conv = self.conv1d.weight
        b_conv = self.conv1d.bias
        k_sz = int(self.conv_kernel_size)

        if cu is not None and batch_size == 1 and cu.numel() > 2:
            cu_list = cu.tolist()
            chunks = []
            for s, e in zip(cu_list[:-1], cu_list[1:]):
                seg = mixed_qkv[:, :, s:e]
                seg_c = F.conv1d(F.pad(seg, (k_sz - 1, 0)), w_conv, b_conv, groups=w_conv.shape[0])
                chunks.append(F.silu(seg_c))
            mixed_qkv = torch.cat(chunks, dim=-1)
        else:
            mixed_qkv = F.silu(
                F.conv1d(F.pad(mixed_qkv, (k_sz - 1, 0)), w_conv, b_conv, groups=w_conv.shape[0])
            )

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        active_fla = getattr(mq, "_nate_judge_fla_fn", None)
        force_fla = getattr(mq, "_nate_judge_force_use_fla", None)
        run_fla = (
            active_fla is not None
            and force_fla is not False
            and _device_supports_ampere_kernels(query.device)
        )
        if run_fla:
            core_attn_out, _ = active_fla(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu,
            )
        else:
            core_attn_out, _ = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu,
            )
        core_attn_out = self.norm(core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))

    def _packed_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask=None,
        past_key_values=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        cu = kwargs.get("cu_seq_lens_q", None)
        max_len = kwargs.get("max_seqlen_q", None)
        active_varlen = getattr(mq, "_nate_judge_varlen_fn", None)
        force_varlen = getattr(mq, "_nate_judge_force_use_varlen", None)
        run_varlen = (
            active_varlen is not None
            and force_varlen is not False
            and cu is not None
            and input_shape[0] == 1
            and _device_supports_ampere_kernels(query_states.device)
        )

        if run_varlen:
            q_v = query_states[0].transpose(0, 1).contiguous()
            k_v = key_states[0].transpose(0, 1).contiguous()
            v_v = value_states[0].transpose(0, 1).contiguous()
            ml = int(max_len) if max_len is not None else int(input_shape[1])
            attn_out = active_varlen(
                q_v, k_v, v_v, cu, cu, ml, ml, window_size=(-1, 0), enable_gqa=True, scale=self.scaling
            )
            attn_out = attn_out.reshape(*input_shape, -1).contiguous()
        elif cu is not None and input_shape[0] == 1 and cu.numel() > 2:
            cu_list = cu.tolist()
            chunks = []
            for s, e in zip(cu_list[:-1], cu_list[1:]):
                if e <= s:
                    continue
                seg_out = F.scaled_dot_product_attention(
                    query_states[:, :, s:e],
                    key_states[:, :, s:e],
                    value_states[:, :, s:e],
                    enable_gqa=True,
                    is_causal=True,
                    scale=self.scaling,
                )
                chunks.append(seg_out.transpose(1, 2).reshape(1, e - s, -1))
            attn_out = torch.cat(chunks, dim=1).contiguous() if chunks else hidden_states.new_empty(
                (*input_shape, query_states.shape[1] * self.head_dim)
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                query_states, key_states, value_states, enable_gqa=True, is_causal=True, scale=self.scaling
            )
            attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()

        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out), None

    mq.Qwen3_5GatedDeltaNet.forward = _packed_gdn_forward
    mq.Qwen3_5Attention.forward = _packed_attn_forward
    mq._nate_judge_packed_patched = True


class NateJudgeModel(nn.Module):
    """Zero-prompt-overhead 22-head NVFP4 quality, reasoning, and defect judge."""

    def __init__(self, backbone: nn.Module, hidden_size: int, head_dim: int = TOTAL_HEAD_DIM) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.head_norm = nn.RMSNorm(self.hidden_size, eps=1e-6)
        self.score_head = nn.Linear(self.hidden_size, head_dim, bias=True)

    @torch.no_grad()
    def forward_packed(
        self,
        packed_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        inputs_embeds = self.backbone.embed_tokens(packed_ids)
        pos_4d = position_ids.unsqueeze(0).expand(4, -1, -1)
        pos_3d = pos_4d[1:]
        text_pos = pos_4d[0]
        position_embeddings = self.backbone.rotary_emb(inputs_embeds, pos_3d)
        attn_map = {"full_attention": None, "linear_attention": None}

        h = inputs_embeds
        for i, layer in enumerate(self.backbone.layers):
            lt = self.backbone.config.layer_types[i]
            h = layer(
                h,
                position_embeddings=position_embeddings,
                attention_mask=attn_map[lt],
                position_ids=text_pos,
                use_cache=False,
                cu_seq_lens_q=cu_seqlens,
                max_seqlen_q=max_seqlen,
            )
        h = self.backbone.norm(h)
        pooled = self.head_norm(h[0, last_token_indices])
        return self.score_head(pooled)


def _collect_nvfp4_targets(backbone: nn.Module) -> List[Tuple[str, int, int]]:
    targets: List[Tuple[str, int, int]] = []
    for name, mod in backbone.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if mod.in_features < 32 or mod.out_features < 32:
            continue
        if (mod.in_features % 32) != 0 or (mod.out_features % 32) != 0:
            continue
        if any(sub in name for sub in QWEN35_EXCLUDED):
            continue
        targets.append((name, int(mod.in_features), int(mod.out_features)))
    return targets


def _replace_nvfp4_linears(backbone: nn.Module) -> int:
    replaced = 0
    for name, in_f, out_f in _collect_nvfp4_targets(backbone):
        p_name, _, attr = name.rpartition(".")
        parent = backbone.get_submodule(p_name) if p_name else backbone
        setattr(parent, attr, InferNativeNVFP4Linear.empty_placeholder(in_f, out_f))
        replaced += 1
    return replaced


def _resolve_backend_plan(device: Union[str, torch.device, None], backend: str) -> Dict[str, Any]:
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}")

    if backend == "auto":
        return detect_optimal_backend(device=device)

    dev_str = str(device) if device not in (None, "auto") else ""
    if backend == "cpu_fp32":
        info = detect_optimal_backend(device="cpu")
        info["device"] = dev_str or "cpu"
        return info
    if backend == "mps_fp16":
        info = detect_optimal_backend(device="mps")
        info["device"] = dev_str or "mps"
        return info

    # Explicit CUDA backend requested
    target_dev = dev_str or ("cuda" if torch.cuda.is_available() else "cpu")
    if not target_dev.startswith("cuda"):
        raise RuntimeError(f"Backend {backend!r} requires a CUDA device, got device={target_dev!r}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"Backend {backend!r} requires CUDA, but torch.cuda.is_available() is False")

    info = detect_optimal_backend(device=target_dev)
    dev_idx = _parse_cuda_index(target_dev)
    major, _ = torch.cuda.get_device_capability(dev_idx)
    sm = int(major) * 10

    if backend == "nvfp4_sm120":
        if not info["has_vllm_fp4"]:
            raise RuntimeError("Backend 'nvfp4_sm120' requires `vllm` (`cutlass_scaled_fp4_mm` / `scaled_fp4_quant`).")
        info.update({"backend": "nvfp4_sm120", "compute_dtype": "bfloat16", "static_weights_gb": 3.29, "max_pack_tokens": 24576})
    elif backend == "fp8_w8a8":
        if not info["has_scaled_mm"]:
            raise RuntimeError("Backend 'fp8_w8a8' requires `torch._scaled_mm`.")
        info.update({"backend": "fp8_w8a8", "compute_dtype": "bfloat16", "static_weights_gb": 4.85, "max_pack_tokens": 24576})
    elif backend == "bf16_dequant":
        info.update({"backend": "bf16_dequant", "compute_dtype": "bfloat16", "static_weights_gb": 8.41, "max_pack_tokens": 16384})
    elif backend == "w4a16_streaming":
        info.update({
            "backend": "w4a16_streaming",
            "compute_dtype": "bfloat16" if sm >= 80 else "float16",
            "static_weights_gb": 3.29,
            "max_pack_tokens": 8192 if info["vram_gb"] >= 14.0 else 4096,
        })
    return info


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[name]


def load_nate_judge(
    repo_or_dir: Union[str, Path] = "arvedo/nate-judge",
    device: Union[str, torch.device, None] = "auto",
    revision: Optional[str] = None,
    backend: str = "auto",
) -> Tuple[NateJudgeModel, Any, Dict[str, Any]]:
    """Loads `arvedo/nate-judge` from `model.safetensors` + text-only `config.json` on any backend."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    backend_info = _resolve_backend_plan(device=device, backend=backend)
    selected_backend = backend_info["backend"]
    target_device = backend_info["device"]
    compute_dtype = _dtype_from_name(backend_info["compute_dtype"])

    local_dir = Path(repo_or_dir)
    if not local_dir.is_dir():
        local_dir = Path(
            snapshot_download(
                str(repo_or_dir),
                revision=revision,
                allow_patterns=[
                    "config.json",
                    "calibration.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                ],
            )
        )

    cfg_raw = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    if "text_config" in cfg_raw:
        text_cfg = Qwen3_5TextConfig(**cfg_raw["text_config"])
    else:
        filtered = {k: v for k, v in cfg_raw.items() if k not in ("nate_judge", "architectures")}
        text_cfg = Qwen3_5TextConfig(**filtered)

    with torch.device("meta"):
        backbone = Qwen3_5TextModel(text_cfg)
        quant_targets = _collect_nvfp4_targets(backbone)
        if selected_backend == "nvfp4_sm120":
            _replace_nvfp4_linears(backbone)
        model = NateJudgeModel(backbone, int(text_cfg.hidden_size))

    if hasattr(model.backbone, "rotary_emb") and any(b.is_meta for b in model.backbone.rotary_emb.buffers()):
        rot_cls = type(model.backbone.rotary_emb)
        model.backbone.rotary_emb = rot_cls(config=text_cfg)

    sf_path = local_dir / "model.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"Expected safetensors checkpoint at {sf_path}")
    sd = load_file(str(sf_path), device="cpu")

    if selected_backend == "nvfp4_sm120":
        model.load_state_dict(sd, strict=True, assign=True)
    else:
        materialized_prefixes: List[str] = []
        for name, in_f, out_f in quant_targets:
            prefix = f"backbone.{name}"
            materialized_prefixes.append(f"{prefix}.")
            w_q = sd.pop(f"{prefix}.w_q")
            w_sf = sd.pop(f"{prefix}.w_sf")
            w_s2 = sd.pop(f"{prefix}.w_s2")
            bias = sd.pop(f"{prefix}.bias", None)

            p_name, _, attr = name.rpartition(".")
            parent = model.backbone.get_submodule(p_name) if p_name else model.backbone

            if selected_backend == "fp8_w8a8":
                mod: nn.Module = _FP8DynLinear.from_nvfp4(
                    in_f, out_f, w_q, w_sf, w_s2, bias=bias, out_dtype=compute_dtype
                )
            elif selected_backend == "w4a16_streaming":
                mod = W4A16StreamingLinear(
                    in_f,
                    out_f,
                    w_q,
                    w_sf,
                    w_s2,
                    bias=bias.to(compute_dtype) if bias is not None else None,
                    compute_dtype=compute_dtype,
                )
            elif selected_backend == "mps_fp16":
                # MPS lacks float8_e4m3fn support: convert scales E4M3FN -> FP32 -> FP16 on CPU first.
                w_sf_f16 = w_sf.to(torch.float32).to(torch.float16) if w_sf.dtype == torch.float8_e4m3fn else w_sf.to(torch.float16)
                w_dense = dequant_nvfp4_weight(w_q, w_sf_f16, w_s2, out_dtype=torch.float16)
                lin = nn.Linear(in_f, out_f, bias=(bias is not None), dtype=torch.float16)
                lin.weight = nn.Parameter(w_dense, requires_grad=False)
                if bias is not None:
                    lin.bias = nn.Parameter(bias.to(torch.float16), requires_grad=False)
                mod = lin
            else:
                # bf16_dequant or cpu_fp32: sequential per-layer dequantization
                w_dense = dequant_nvfp4_weight(w_q, w_sf, w_s2, out_dtype=compute_dtype)
                lin = nn.Linear(in_f, out_f, bias=(bias is not None), dtype=compute_dtype)
                lin.weight = nn.Parameter(w_dense, requires_grad=False)
                if bias is not None:
                    lin.bias = nn.Parameter(bias.to(compute_dtype), requires_grad=False)
                mod = lin

            if target_device.startswith("cuda"):
                mod = mod.to(target_device)
            setattr(parent, attr, mod)
            del w_q, w_sf, w_s2

        # Align remaining non-quantized weights (embed_tokens, conv1d, norm, head_norm, score_head) with compute_dtype
        for k in list(sd.keys()):
            t = sd[k]
            if not torch.is_floating_point(t):
                continue
            if selected_backend == "mps_fp16":
                if t.dtype == torch.float8_e4m3fn:
                    sd[k] = t.to(torch.float32).to(torch.float16)
                elif t.dtype != torch.float16:
                    sd[k] = t.to(torch.float16)
            elif selected_backend == "cpu_fp32":
                if t.dtype != torch.float32:
                    sd[k] = t.to(torch.float32)
            elif compute_dtype == torch.float16 and t.dtype == torch.bfloat16:
                sd[k] = t.to(torch.float16)

        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:10]}")
        bad_missing = [
            m
            for m in missing
            if not m.endswith(".inv_freq") and not any(m.startswith(p) for p in materialized_prefixes)
        ]
        if bad_missing:
            raise RuntimeError(f"Missing keys after loading {selected_backend}: {bad_missing[:10]}")

    for b_name, buf in list(model.named_buffers()):
        if buf.is_meta:
            raise RuntimeError(f"Unmaterialized meta buffer remains after loading: {b_name}")
    for p_name, par in list(model.named_parameters()):
        if par.is_meta:
            raise RuntimeError(f"Unmaterialized meta parameter remains after loading: {p_name}")

    _patch_qwen35_packed_kernels(
        use_fla=bool(backend_info["use_fla"]),
        use_varlen=bool(backend_info["use_varlen_attn"]),
    )
    model.to(target_device).eval()

    cal_path = local_dir / "calibration.json"
    cal: Dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}
    cal["judge_backend"] = selected_backend
    cal["backend_info"] = backend_info
    cal["max_pack_tokens"] = int(backend_info["max_pack_tokens"])
    cal["device"] = target_device

    model.judge_backend = selected_backend  # type: ignore[attr-defined]
    model.backend_info = backend_info       # type: ignore[attr-defined]

    tok = AutoTokenizer.from_pretrained(str(local_dir))
    return model, tok, cal


def decode_predictions(
    logits: torch.Tensor,
    calibration: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Decodes calibrated `[B, 22]` logits into structured quality, score, and domain predictions."""
    bin_lg = logits[..., :NUM_BINARY_HEADS].detach().float()
    sc_lg = logits[..., NUM_BINARY_HEADS : NUM_BINARY_HEADS + NUM_SCORE_CLASSES].detach().float()
    dom_lg = logits[..., NUM_BINARY_HEADS + NUM_SCORE_CLASSES : NUM_BINARY_HEADS + NUM_SCORE_CLASSES + NUM_DOMAIN_CLASSES].detach().float()
    aux_lg = logits[..., -1].detach().float()

    cal = calibration or {}
    t_bin = cal.get("binary_temps", {})
    b_bin = cal.get("binary_biases", {})
    t_score = float(cal.get("score_temp", 1.0))

    bin_probs: Dict[str, np.ndarray] = {}
    for i, name in enumerate(BINARY_HEADS):
        t = float(t_bin.get(name, 1.0))
        b = float(b_bin.get(name, 0.0))
        bin_probs[name] = torch.sigmoid((bin_lg[:, i] + b) / max(0.05, t)).cpu().numpy()

    sc_probs = F.softmax(sc_lg / max(0.05, t_score), dim=-1).cpu().numpy()
    bins = np.arange(NUM_SCORE_CLASSES, dtype=np.float64)
    exp_score = (sc_probs * bins[None, :]).sum(axis=-1)
    dom_idx = dom_lg.argmax(dim=-1).cpu().numpy()
    aux_score = (torch.sigmoid(aux_lg) * 5.0).cpu().numpy()
    return {
        "binary_probs": bin_probs,
        "score_probs": sc_probs,
        "exp_score": exp_score,
        "aux_score": aux_score,
        "domain_idx": dom_idx,
    }


def _pack_documents_qwen35(
    token_lists: Sequence[Sequence[int]],
    device: Union[str, torch.device] = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    flat_ids: List[int] = []
    flat_pos: List[int] = []
    cu = [0]
    last_idx: List[int] = []
    max_len = 1
    for ids in token_lists:
        seg_len = len(ids)
        flat_ids.extend(ids)
        flat_pos.extend(range(seg_len))
        cu.append(cu[-1] + seg_len)
        last_idx.append(cu[-1] - 1)
        if seg_len > max_len:
            max_len = seg_len
    return (
        torch.tensor([flat_ids], device=device, dtype=torch.long),
        torch.tensor([flat_pos], device=device, dtype=torch.long),
        torch.tensor(cu, device=device, dtype=torch.int32),
        max_len,
        torch.tensor(last_idx, device=device, dtype=torch.long),
    )


def _infer_model_device(model: nn.Module, fallback: Union[str, torch.device, None]) -> torch.device:
    for p in model.parameters():
        if not p.is_meta:
            return p.device
    for b in model.buffers():
        if not b.is_meta:
            return b.device
    if fallback in (None, "auto"):
        return torch.device(detect_optimal_backend()["device"])
    return torch.device(fallback)


@torch.no_grad()
def score_texts(
    texts: Sequence[str],
    repo_or_dir: Union[str, Path] = "arvedo/nate-judge",
    model: Optional[NateJudgeModel] = None,
    tok: Optional[Any] = None,
    cal: Optional[Dict[str, Any]] = None,
    device: Union[str, torch.device, None] = "auto",
    max_chunk_tokens: int = 65536,
    max_pack_tokens: Optional[int] = None,
    max_pack_docs: int = 32,
    backend: str = "auto",
) -> List[Dict[str, Any]]:
    """Scores arbitrary-length documents losslessly without input truncation."""
    if model is None or tok is None:
        model, tok, cal = load_nate_judge(
            repo_or_dir=repo_or_dir,
            device=device,
            backend=backend,
        )

    run_device = _infer_model_device(model, device)
    if max_pack_tokens is None:
        if cal and "max_pack_tokens" in cal:
            eff_max_pack = int(cal["max_pack_tokens"])
        elif hasattr(model, "backend_info") and isinstance(model.backend_info, dict):
            eff_max_pack = int(model.backend_info.get("max_pack_tokens", 24576))
        else:
            eff_max_pack = 24576
    else:
        eff_max_pack = int(max_pack_tokens)

    n_docs = len(texts)
    if n_docs == 0:
        return []

    eos = tok.eos_token_id
    chunks_by_doc: List[Tuple[int, List[int]]] = []
    doc_tokens: List[int] = []
    for idx, txt in enumerate(texts):
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            ids = [eos or 0]
        elif eos is not None and ids[-1] != eos:
            ids.append(eos)
        doc_tokens.append(len(ids))
        for start in range(0, len(ids), max_chunk_tokens):
            chunks_by_doc.append((idx, ids[start : start + max_chunk_tokens]))

    chunks_by_doc.sort(key=lambda x: len(x[1]))
    agg_bin: Dict[Tuple[int, str], List[float]] = defaultdict(list)
    agg_sc_w = np.zeros((n_docs, NUM_SCORE_CLASSES), dtype=np.float64)
    agg_cnt = np.zeros((n_docs,), dtype=np.float64)
    dom_votes: Dict[int, np.ndarray] = {i: np.zeros((NUM_DOMAIN_CLASSES,), dtype=np.float64) for i in range(n_docs)}

    def _run_pack(pack: List[Tuple[int, List[int]]]) -> None:
        p_ids, p_pos, cu, ms, last_idx = _pack_documents_qwen35([x[1] for x in pack], device=run_device)
        logits = model.forward_packed(p_ids, p_pos, cu, ms, last_idx)
        dec = decode_predictions(logits, calibration=cal)
        for bi, (doc_i, ch_ids) in enumerate(pack):
            w = float(len(ch_ids))
            for k in BINARY_HEADS:
                agg_bin[(doc_i, k)].append(float(dec["binary_probs"][k][bi]))
            agg_sc_w[doc_i] += dec["score_probs"][bi] * w
            agg_cnt[doc_i] += w
            dom_votes[doc_i][int(dec["domain_idx"][bi])] += w

    cur: List[Tuple[int, List[int]]] = []
    cur_t = 0
    for item in chunks_by_doc:
        seg_len = len(item[1])
        if cur and (cur_t + seg_len > eff_max_pack or len(cur) >= max_pack_docs):
            _run_pack(cur)
            cur = []
            cur_t = 0
        cur.append(item)
        cur_t += seg_len
    if cur:
        _run_pack(cur)

    if run_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()

    sc_probs = agg_sc_w / np.maximum(1.0, agg_cnt[:, None])
    exp_sc = (sc_probs * np.arange(NUM_SCORE_CLASSES)[None, :]).sum(axis=-1)

    results: List[Dict[str, Any]] = []
    for i in range(n_docs):
        b_out: Dict[str, float] = {}
        for k in BINARY_HEADS:
            vals = agg_bin[(i, k)]
            if not vals:
                b_out[k] = 0.5
            elif k in DEFECT_HEADS:
                b_out[k] = round(float(max(vals)), 6)
            else:
                b_out[k] = round(float(min(vals)), 6)
        dom_idx = int(np.argmax(dom_votes[i]))
        results.append({
            "score": round(float(exp_sc[i]), 4),
            "domain": DOMAIN_TAGS[dom_idx],
            "tokens": doc_tokens[i],
            "binary_probs": b_out,
            "score_probs": [round(float(x), 6) for x in sc_probs[i].tolist()],
        })
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Score documents with arvedo/nate-judge (multi-backend NVFP4 loader).")
    ap.add_argument("--repo", default="arvedo/nate-judge", help="HF repo ID or local checkpoint directory.")
    ap.add_argument("--device", default="auto", help="Inference device ('auto', 'cuda', 'mps', 'cpu').")
    ap.add_argument("--backend", default="auto", choices=list(VALID_BACKENDS), help="Inference backend override.")
    ap.add_argument("--max-pack-tokens", type=int, default=None, help="Optional packed token batch cap.")
    ap.add_argument("--text", action="append", default=[], help="Document text to score (repeatable).")
    ap.add_argument("--json-file", type=Path, default=None, help="Optional JSON list of strings to score.")
    args = ap.parse_args(argv)

    texts = list(args.text)
    if args.json_file is not None:
        loaded = json.loads(args.json_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError("--json-file must contain a JSON list of strings")
        texts.extend(str(x) for x in loaded)
    if not texts:
        ap.error("Provide at least one --text or --json-file.")

    t0 = time.time()
    model, tok, cal = load_nate_judge(repo_or_dir=args.repo, device=args.device, backend=args.backend)
    results = score_texts(
        texts,
        model=model,
        tok=tok,
        cal=cal,
        device=args.device,
        max_pack_tokens=args.max_pack_tokens,
    )
    dt = time.time() - t0
    print(
        json.dumps(
            {"backend": cal.get("judge_backend", args.backend), "elapsed_s": round(dt, 4), "results": results},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
