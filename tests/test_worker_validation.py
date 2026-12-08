"""Unit tests for LibreMemo hardware routing and worker validation invariants."""

from __future__ import annotations

import json

import pytest

from librememo.cli import detect_hw_main, recommend_profile
from librememo import worker


def test_rtx_4080_super_16gb_uses_llamacpp_offload_not_vllm():
    """16 GB GPUs must NEVER be sent to 17.67 GB NVFP4 vLLM (would OOM)."""
    hp = recommend_profile(gpu_name="NVIDIA GeForce RTX 4080 SUPER", vram_gb=16.0, compute_cap="8.9", ram_gb=64.0)
    assert hp.profile == "16gb"
    assert "llama-server" in hp.engine
    assert "GGUF" in hp.model_repo
    assert hp.tier == "standard"
    assert hp.ctx_size == 32768
    assert hp.workers == 2
    assert hp.batch_packages == 1


def test_colab_t4_15gb_uses_t4_offload():
    hp = recommend_profile(gpu_name="Tesla T4", vram_gb=14.7, compute_cap="7.5", ram_gb=12.7)
    assert hp.profile == "t4"
    assert "llama-server" in hp.engine
    assert hp.ctx_size == 16384
    assert hp.tier == "standard"
    assert hp.workers == 1


def test_rtx_4090_24gb_uses_vllm_standard_32k():
    hp = recommend_profile(gpu_name="NVIDIA GeForce RTX 4090", vram_gb=24.0, compute_cap="8.9", ram_gb=64.0)
    assert hp.profile == "4090"
    assert "vllm" in hp.engine.lower()
    assert "NVFP4" in hp.model_repo
    assert hp.ctx_size == 32768
    assert hp.tier == "standard"
    assert hp.batch_packages == 5


def test_rtx_5090_blackwell_uses_cutlass_longctx_first():
    hp = recommend_profile(
        gpu_name="NVIDIA GeForce RTX 5090", vram_gb=31.8, compute_cap="12.0", ram_gb=64.0, os_name="Linux"
    )
    assert hp.profile == "5090"
    assert "CUTLASS" in hp.engine
    assert hp.tier == "longctx_first"
    assert hp.ctx_size is None  # Native 262,144 ctx on Linux


def test_a100_80gb_uses_native_ctx_longctx_first():
    hp = recommend_profile(gpu_name="NVIDIA A100-SXM4-80GB", vram_gb=80.0, compute_cap="8.0", ram_gb=160.0)
    assert hp.profile == "h100"
    assert hp.ctx_size is None
    assert hp.tier == "longctx_first"
    assert hp.batch_packages == 15


def test_jetson_orin_64gb_uses_jetson_containers_longctx_first():
    hp = recommend_profile(
        gpu_name="Orin", vram_gb=64.0, compute_cap="8.7", ram_gb=64.0, is_jetson=True, os_name="Linux", arch="aarch64"
    )
    assert hp.profile == "jetson"
    assert hp.tier == "longctx_first"
    assert hp.ctx_size == 131072
    assert "librememo-jetson" in hp.docker_image


def test_apple_silicon_m4_256gb_and_32gb():
    hp_big = recommend_profile(
        gpu_name="Apple M4 Max", vram_gb=256.0, compute_cap="Metal", ram_gb=256.0, is_apple_silicon=True
    )
    assert hp_big.tier == "longctx_first"
    assert hp_big.ctx_size == 131072

    hp_mid = recommend_profile(
        gpu_name="Apple M3 Pro", vram_gb=32.0, compute_cap="Metal", ram_gb=32.0, is_apple_silicon=True
    )
    assert hp_mid.tier == "standard"
    assert hp_mid.ctx_size == 32768


def test_detect_hw_cli_json_output(capsys: pytest.CaptureFixture[str]):
    rc = detect_hw_main(["--json", "--mock-gpu", "NVIDIA GeForce RTX 4080 SUPER,16376,8.9,64"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["profile"] == "16gb"
    assert data["tier"] == "standard"


def test_worker_schema_and_constants():
    assert worker.DEFAULT_REPO == "arvedo/librememo-v2-synth-factory"
    assert worker.CLAIM_TTL_SECONDS == 12 * 3600
    assert "request_sha256" in worker.OUT_SCHEMA.names
    assert "tool_calls" in worker.OUT_SCHEMA.names


def test_worker_title_prompt_echo_guards():
    base_job = {
        "job_id": "test_job_1",
        "request_sha256": "0" * 64,
        "pkg_id": "pkg_S8001",
        "tier": "standard",
        "task": "librechat_title",
        "origin_group": "test",
        "sim_kind": "test",
        "language": "en",
        "schema_mode": "title_comp",
        "reasoning_effort": "none",
        "memorization_effort": "none",
        "expected_op_kind": "TITLE",
        "messages_json": json.dumps([{"role": "user", "content": "test123"}]),
        "source": "unit_test",
    }

    # Meta-only echo is rejected
    row, err = worker.validate_response_row(base_job, {"content": "Title Summary"})
    assert row is None and err == "title_meta_echo"

    # Multilingual chatty prefixes are rejected
    for prefix_title in ("Title: Chess Setup", "Titel: Schach", "Título: Ajedrez", "Titre: Échecs", "Titolo: Scacchi"):
        row, err = worker.validate_response_row(base_job, {"content": prefix_title})
        assert row is None and err == "title_chatty_prefix", (prefix_title, row, err)

    # Trailing prompt-echo suffix is cleanly stripped off valid titles
    row, err = worker.validate_response_row(base_job, {"content": "test123 Title Summary"})
    assert err is None and row is not None and row["answer_body"] == "test123"

    # Structured title suffix is stripped cleanly and JSON preserved
    struct_job = {**base_job, "schema_mode": "title_struct"}
    row, err = worker.validate_response_row(
        struct_job,
        {"content": json.dumps({"language": "English", "title": "test123 - Title Request"})},
    )
    assert err is None and row is not None
    assert json.loads(row["answer_body"])["title"] == "test123"

