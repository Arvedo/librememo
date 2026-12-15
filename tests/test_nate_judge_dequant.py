"""Unit tests for multi-backend NVFP4 dequantization, routing, and pure-PyTorch GDN fallback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
pytest.importorskip("safetensors")

from librememo import nate_judge as nj

_E2M1_REF = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _make_synthetic_nvfp4(
    out_features: int,
    in_features: int,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds synthetic packed NVFP4 `(w_q, w_sf_swiz, w_sf_unswiz, w_s2, ref_f32)` matching nvfp4_linear_qat."""
    assert in_features % 16 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    lo = torch.randint(0, 16, (out_features, in_features // 2), generator=g, dtype=torch.uint8)
    hi = torch.randint(0, 16, (out_features, in_features // 2), generator=g, dtype=torch.uint8)
    w_q = (lo | (hi << 4)).to(torch.uint8)

    ks = in_features // 16
    w_sf_raw = (torch.rand((out_features, ks), generator=g, dtype=torch.float32) * 3.5 + 0.25).to(torch.float8_e4m3fn)
    w_sf_swiz = nj.swizzle_blockscale_2d(w_sf_raw)
    w_s2 = torch.tensor(0.03125, dtype=torch.float32)

    vals = torch.stack((_E2M1_REF[lo.long()], _E2M1_REF[hi.long()]), dim=-1).reshape(out_features, ks, 16)
    sf_f32 = w_sf_raw.to(torch.float32) * w_s2.reshape(1, 1)
    ref_f32 = (vals * sf_f32.unsqueeze(-1)).reshape(out_features, in_features)
    return w_q, w_sf_swiz, w_sf_raw, w_s2, ref_f32


def _recurrent_gdn_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    """Simple recurrent gated delta rule reference in float32."""
    if use_qk_l2norm:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    q, k, v, b, g_t = [x.transpose(1, 2).float() for x in (query, key, value, beta, g)]
    bsz, n_heads, seq_len, k_dim = k.shape
    v_dim = v.shape[-1]
    q = q * (1.0 / (k_dim ** 0.5))
    state = torch.zeros((bsz, n_heads, k_dim, v_dim), dtype=torch.float32, device=q.device)
    out = torch.zeros((bsz, n_heads, seq_len, v_dim), dtype=torch.float32, device=q.device)
    for t in range(seq_len):
        state = state * g_t[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (state * k[:, :, t].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, :, t] - kv_mem) * b[:, :, t].unsqueeze(-1)
        state = state + k[:, :, t].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = (state * q[:, :, t].unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).to(query.dtype)


def test_dequant_nvfp4_weight_matches_reference_math():
    """Tests synthetic NVFP4 pack/swizzle -> pure-PyTorch dequant equivalence (non-128 M, non-4 Ks)."""
    w_q, w_sf_swiz, w_sf_raw, w_s2, ref_f32 = _make_synthetic_nvfp4(out_features=137, in_features=160, seed=7)

    got_f32 = nj.dequant_nvfp4_weight(w_q, w_sf_swiz, w_s2, out_dtype=torch.float32)
    assert got_f32.dtype == torch.float32
    assert got_f32.shape == (137, 160)
    assert float((got_f32 - ref_f32).abs().max().item()) <= 1e-5

    # Verify exact nvfp4_linear_qat bfloat16 reference arithmetic:
    lo = (w_q & 0x0F).long()
    hi = ((w_q >> 4) & 0x0F).long()
    lut_bf = _E2M1_REF.to(torch.bfloat16)
    vals_bf = torch.stack((lut_bf[lo], lut_bf[hi]), dim=-1).reshape(137, 10, 16)
    sf_bf = (w_sf_raw.to(torch.float32) * w_s2.float().reshape(1, 1)).to(torch.bfloat16)
    ref_bf16 = (vals_bf * sf_bf.unsqueeze(-1)).reshape(137, 160)

    got_bf16 = nj.dequant_nvfp4_weight(w_q, w_sf_swiz, w_s2, out_dtype=torch.bfloat16)
    assert got_bf16.dtype == torch.bfloat16
    assert float((got_bf16.float() - ref_bf16.float()).abs().max().item()) <= 1e-5

    # Verify unswizzled (explicit opt-out) and CPU-cast FP16 scale inputs (MPS preparation path)
    got_unswiz = nj.dequant_nvfp4_weight(w_q, w_sf_raw, w_s2, out_dtype=torch.float32, is_swizzled=False)
    assert float((got_unswiz - ref_f32).abs().max().item()) <= 1e-5

    w_sf_fp16 = w_sf_swiz.to(torch.float32).to(torch.float16)
    got_fp16 = nj.dequant_nvfp4_weight(w_q, w_sf_fp16, w_s2, out_dtype=torch.float16)
    assert got_fp16.dtype == torch.float16
    assert float((got_fp16.float() - ref_f32).abs().max().item()) < 1e-3


def test_dequant_nvfp4_weight_aligned_swizzled_shapes():
    """Regression test: aligned (M%128==0, Ks%4==0) swizzled scales MUST still be unswizzled."""
    for m_out, k_in, seed in [(128, 64, 11), (256, 256, 22), (256, 512, 33)]:
        w_q, w_sf_swiz, w_sf_raw, w_s2, ref_f32 = _make_synthetic_nvfp4(out_features=m_out, in_features=k_in, seed=seed)
        ks = k_in // 16
        assert w_sf_swiz.shape == (m_out, ks)
        assert not torch.equal(w_sf_swiz, w_sf_raw)

        got_f32 = nj.dequant_nvfp4_weight(w_q, w_sf_swiz, w_s2, out_dtype=torch.float32)
        assert float((got_f32 - ref_f32).abs().max().item()) <= 1e-5

        got_unswiz = nj.dequant_nvfp4_weight(w_q, w_sf_raw, w_s2, out_dtype=torch.float32, is_swizzled=False)
        assert float((got_unswiz - ref_f32).abs().max().item()) <= 1e-5
        with pytest.raises(ValueError, match="unswizzled scale shape"):
            nj.dequant_nvfp4_weight(w_q, torch.zeros((m_out + 1, ks)), w_s2, is_swizzled=False)

    # Also verify W4A16StreamingLinear matches dense nn.Linear on an aligned (256, 256) layer
    w_q, w_sf_swiz, _, w_s2, ref_f32 = _make_synthetic_nvfp4(out_features=256, in_features=256, seed=44)
    x = torch.randn((2, 3, 256), dtype=torch.bfloat16)
    streaming = nj.W4A16StreamingLinear(256, 256, w_q, w_sf_swiz, w_s2, compute_dtype=torch.bfloat16)
    dense = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        dense.weight.copy_(ref_f32.to(torch.bfloat16))
    y_stream = streaming(x)
    y_dense = dense(x)
    assert float((y_stream.float() - y_dense.float()).abs().max().item()) < 5e-2


@pytest.mark.parametrize(
    "dtype,tol",
    [
        (torch.float32, 1e-5),
        (torch.bfloat16, 1e-2),
        (torch.float16, 1e-2),
    ],
)
def test_w4a16_streaming_linear_forward_parity(dtype: torch.dtype, tol: float):
    """W4A16StreamingLinear matches dense dequantized nn.Linear across fp32/bf16/fp16."""
    w_q, w_sf_swiz, _, w_s2, _ = _make_synthetic_nvfp4(out_features=64, in_features=96, seed=19)
    bias = torch.randn((64,), dtype=torch.float32) * 0.1
    x = torch.randn((2, 5, 96), dtype=dtype)

    streaming = nj.W4A16StreamingLinear(
        in_features=96,
        out_features=64,
        w_q=w_q,
        w_sf=w_sf_swiz,
        w_s2=w_s2,
        bias=bias.to(dtype),
        compute_dtype=dtype,
    )
    w_dense = nj.dequant_nvfp4_weight(w_q, w_sf_swiz, w_s2, out_dtype=dtype)
    dense = nn.Linear(96, 64, bias=True, dtype=dtype)
    with torch.no_grad():
        dense.weight.copy_(w_dense)
        dense.bias.copy_(bias.to(dtype))

    y_stream = streaming(x)
    y_dense = dense(x)
    assert y_stream.dtype == dtype
    max_diff = float((y_stream.float() - y_dense.float()).abs().max().item())
    assert max_diff < tol


def _patch_hw(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_avail: bool,
    cc: tuple[int, int] = (0, 0),
    vram_gb: float = 0.0,
    gpu_name: str = "",
    mps_avail: bool = False,
    has_vllm: bool = False,
    has_scaled_mm: bool = True,
    has_fla: bool = False,
    has_varlen: bool = False,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_avail)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: cc)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(name=gpu_name, total_memory=int(vram_gb * (1024 ** 3))),
    )
    monkeypatch.setattr(nj, "_has_mps", lambda: mps_avail)
    monkeypatch.setattr(nj, "_has_vllm_cutlass_fp4", lambda: has_vllm)
    monkeypatch.setattr(nj, "_has_torch_scaled_mm", lambda: has_scaled_mm)
    monkeypatch.setattr(nj, "_has_fla", lambda: has_fla)
    monkeypatch.setattr(nj, "_has_varlen_attn", lambda: has_varlen)


@pytest.mark.parametrize(
    "case",
    [
        {"name": "SM120_5090", "cuda": True, "cc": (12, 0), "vram": 32.0, "vllm": True, "fla": True, "varlen": True, "expected": "nvfp4_sm120", "dtype": "bfloat16"},
        {"name": "SM100_B200", "cuda": True, "cc": (10, 0), "vram": 180.0, "vllm": True, "fla": True, "varlen": True, "expected": "nvfp4_sm120", "dtype": "bfloat16"},
        {"name": "SM120_no_vllm", "cuda": True, "cc": (12, 0), "vram": 16.0, "vllm": False, "fla": False, "varlen": False, "expected": "fp8_w8a8", "dtype": "bfloat16"},
        {"name": "SM90_H100", "cuda": True, "cc": (9, 0), "vram": 80.0, "vllm": False, "fla": True, "varlen": True, "expected": "fp8_w8a8", "dtype": "bfloat16"},
        {"name": "SM89_4090", "cuda": True, "cc": (8, 9), "vram": 24.0, "vllm": False, "fla": True, "varlen": True, "expected": "fp8_w8a8", "dtype": "bfloat16"},
        {"name": "SM86_3090_24G", "cuda": True, "cc": (8, 6), "vram": 24.0, "vllm": False, "fla": True, "varlen": True, "expected": "bf16_dequant", "dtype": "bfloat16"},
        {"name": "SM86_3060_12G", "cuda": True, "cc": (8, 6), "vram": 12.0, "vllm": False, "fla": True, "varlen": True, "expected": "w4a16_streaming", "dtype": "bfloat16"},
        {"name": "SM75_T4_15G", "cuda": True, "cc": (7, 5), "vram": 15.0, "vllm": False, "fla": True, "varlen": True, "expected": "w4a16_streaming", "dtype": "float16"},
        {"name": "Apple_MPS", "cuda": False, "mps": True, "expected": "mps_fp16", "dtype": "float16"},
        {"name": "CPU_Fallback", "cuda": False, "mps": False, "expected": "cpu_fp32", "dtype": "float32"},
    ],
)
def test_detect_optimal_backend_routing_matrix(monkeypatch: pytest.MonkeyPatch, case: dict):
    """Validates automatic backend selection across Blackwell, Hopper, Ada, Ampere, Turing, MPS, and CPU."""
    _patch_hw(
        monkeypatch,
        cuda_avail=case.get("cuda", False),
        cc=case.get("cc", (0, 0)),
        vram_gb=case.get("vram", 0.0),
        gpu_name=case["name"],
        mps_avail=case.get("mps", False),
        has_vllm=case.get("vllm", False),
        has_fla=case.get("fla", False),
        has_varlen=case.get("varlen", False),
    )
    info = nj.detect_optimal_backend()
    assert info["backend"] == case["expected"]
    assert info["compute_dtype"] == case["dtype"]
    assert isinstance(info["max_pack_tokens"], int) and info["max_pack_tokens"] >= 2048
    if case["name"] == "SM75_T4_15G":
        assert info["use_fla"] is False
        assert info["use_varlen_attn"] is False
    if case["name"] == "SM86_3090_24G":
        assert info["use_fla"] is True
        assert info["use_varlen_attn"] is True


def test_torch_chunk_gated_delta_rule_matches_recurrent_and_isolates_packed_docs():
    """Pure-PyTorch GDN matches recurrent reference and isolates packed `cu_seqlens` segments."""
    torch.manual_seed(123)
    bsz, seq_len, n_heads, k_dim, v_dim = 2, 73, 4, 16, 16
    q = torch.randn(bsz, seq_len, n_heads, k_dim)
    k = torch.randn(bsz, seq_len, n_heads, k_dim)
    v = torch.randn(bsz, seq_len, n_heads, v_dim)
    g = -torch.rand(bsz, seq_len, n_heads) * 0.5
    beta = torch.sigmoid(torch.randn(bsz, seq_len, n_heads))

    out_chunk, _ = nj.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, chunk_size=64, use_qk_l2norm_in_kernel=True
    )
    out_ref = _recurrent_gdn_reference(q, k, v, g=g, beta=beta, use_qk_l2norm=True)
    assert float((out_chunk - out_ref).abs().max().item()) < 1e-4

    # Packed cu_seqlens isolation check: doc1 (len=19) + doc2 (len=31)
    q_p = torch.randn(1, 50, n_heads, k_dim)
    k_p = torch.randn(1, 50, n_heads, k_dim)
    v_p = torch.randn(1, 50, n_heads, v_dim)
    g_p = -torch.rand(1, 50, n_heads) * 0.5
    b_p = torch.sigmoid(torch.randn(1, 50, n_heads))
    cu = torch.tensor([0, 19, 50], dtype=torch.int32)

    out_packed, _ = nj.torch_chunk_gated_delta_rule(
        q_p, k_p, v_p, g=g_p, beta=b_p, use_qk_l2norm_in_kernel=True, cu_seqlens=cu
    )
    out_d1, _ = nj.torch_chunk_gated_delta_rule(
        q_p[:, :19], k_p[:, :19], v_p[:, :19], g=g_p[:, :19], beta=b_p[:, :19], use_qk_l2norm_in_kernel=True
    )
    out_d2, _ = nj.torch_chunk_gated_delta_rule(
        q_p[:, 19:], k_p[:, 19:], v_p[:, 19:], g=g_p[:, 19:], beta=b_p[:, 19:], use_qk_l2norm_in_kernel=True
    )
    assert float((out_packed[:, :19] - out_d1).abs().max().item()) <= 1e-6
    assert float((out_packed[:, 19:] - out_d2).abs().max().item()) <= 1e-6


def test_tiny_qwen35_nvfp4_checkpoint_cpu_and_w4a16_parity(tmp_path: Path):
    """End-to-end tiny checkpoint load + packed scoring on `cpu_fp32` and `w4a16_streaming`."""
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    (tmp_path / "calibration.json").write_text(json.dumps({"score_temp": 1.0}), encoding="utf-8")

    torch.manual_seed(99)
    backbone = Qwen3_5TextModel(cfg)
    model = nj.NateJudgeModel(backbone, int(cfg.hidden_size))
    quant_names = {n for n, _, _ in nj._collect_nvfp4_targets(model.backbone)}
    assert len(quant_names) > 0

    sd = {}
    for k, t in model.state_dict().items():
        if k.startswith("backbone.") and k.endswith(".weight"):
            mod_name = k[len("backbone.") : -len(".weight")]
            if mod_name in quant_names:
                out_f, in_f = t.shape
                w_q, w_sf_swiz, _, w_s2, _ = _make_synthetic_nvfp4(out_f, in_f, seed=abs(hash(mod_name)) % 10000)
                sd[f"backbone.{mod_name}.w_q"] = w_q
                sd[f"backbone.{mod_name}.w_sf"] = w_sf_swiz
                sd[f"backbone.{mod_name}.w_s2"] = w_s2
                continue
        sd[k] = t.detach().clone().to(torch.bfloat16) if torch.is_floating_point(t) else t.detach().clone()

    save_file(sd, str(tmp_path / "model.safetensors"))

    class _DummyTok:
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(c) % 60) + 2) for c in text[:24]]

    from transformers import AutoTokenizer

    orig_from_pretrained = AutoTokenizer.from_pretrained
    try:
        AutoTokenizer.from_pretrained = staticmethod(lambda *a, **kw: _DummyTok())  # type: ignore[assignment]
        m_cpu, tok_cpu, meta_cpu = nj.load_nate_judge(tmp_path, device="cpu", backend="cpu_fp32")
    finally:
        AutoTokenizer.from_pretrained = orig_from_pretrained  # type: ignore[assignment]

    assert meta_cpu["judge_backend"] == "cpu_fp32"
    assert m_cpu.judge_backend == "cpu_fp32"

    nj._patch_qwen35_packed_kernels(use_fla=False, use_varlen=False)
    p_ids, p_pos, cu, ms, last_idx = nj._pack_documents_qwen35([[2, 3, 4, 1], [5, 6, 7, 8, 9, 1]], device="cpu")
    logits = m_cpu.forward_packed(p_ids, p_pos, cu, ms, last_idx)
    assert logits.shape == (2, nj.TOTAL_HEAD_DIM)

    res = nj.score_texts(["hello world", "second test doc"], model=m_cpu, tok=tok_cpu, cal=meta_cpu, device="cpu")
    assert len(res) == 2
    assert 0.0 <= res[0]["score"] <= 5.0
    assert res[0]["domain"] in nj.DOMAIN_TAGS

    # Verify W4A16StreamingLinear end-to-end parity vs cpu_fp32 on the same tiny Qwen3.5 checkpoint
    m_stream = nj.NateJudgeModel(Qwen3_5TextModel(cfg), int(cfg.hidden_size))
    from safetensors.torch import load_file

    raw_sd = load_file(str(tmp_path / "model.safetensors"), device="cpu")
    for mod_name in sorted(quant_names):
        p_name, _, attr = mod_name.rpartition(".")
        parent = m_stream.backbone.get_submodule(p_name) if p_name else m_stream.backbone
        orig_lin = getattr(parent, attr)
        setattr(
            parent,
            attr,
            nj.W4A16StreamingLinear(
                orig_lin.in_features,
                orig_lin.out_features,
                raw_sd.pop(f"backbone.{mod_name}.w_q"),
                raw_sd.pop(f"backbone.{mod_name}.w_sf"),
                raw_sd.pop(f"backbone.{mod_name}.w_s2"),
                compute_dtype=torch.float32,
            ),
        )
    for k in list(raw_sd.keys()):
        if torch.is_floating_point(raw_sd[k]):
            raw_sd[k] = raw_sd[k].to(torch.float32)
    m_stream.load_state_dict(raw_sd, strict=False, assign=True)
    m_stream.eval()
    logits_stream = m_stream.forward_packed(p_ids, p_pos, cu, ms, last_idx)
    assert float((logits - logits_stream).abs().max().item()) < 1e-5


def test_fp8_dyn_linear_from_nvfp4_and_mps_scale_cast():
    """Verifies _FP8DynLinear.from_nvfp4 buffers and MPS float8->float32->fp16 scale conversion."""
    w_q, w_sf_swiz, _, w_s2, ref_f32 = _make_synthetic_nvfp4(out_features=32, in_features=64, seed=5)
    fp8_mod = nj._FP8DynLinear.from_nvfp4(64, 32, w_q, w_sf_swiz, w_s2, out_dtype=torch.bfloat16)
    assert fp8_mod.weight_fp8.dtype == torch.float8_e4m3fn
    assert fp8_mod.weight_fp8.shape == (32, 64)
    assert fp8_mod.w_scale.dtype == torch.float32
    reconstructed = fp8_mod.weight_fp8.float() * fp8_mod.w_scale
    assert float((reconstructed - ref_f32).abs().mean().item()) < 0.05

    # MPS scale cast path: zero float8_e4m3fn / bfloat16 tensors remain
    w_sf_f16 = w_sf_swiz.to(torch.float32).to(torch.float16)
    w_mps = nj.dequant_nvfp4_weight(w_q, w_sf_f16, w_s2, out_dtype=torch.float16)
    assert w_mps.dtype == torch.float16
    assert float((w_mps.float() - ref_f32).abs().max().item()) < 1e-3


def test_public_release_no_internal_brands():
    """Ensures public nate_judge.py contains no internal brand names, LAN IPs, or local paths."""
    text = Path(nj.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("chatti", "renate", "herkules", "konklusiv", "ai_suite", "192.168.", "c:\\users"):
        assert forbidden not in text
