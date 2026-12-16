"""Unit tests for Nate-V3 contributor worker, manifest minter, PR verifier, and CLI."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from distributed_factory import mint_nate_scan_units as minter
from distributed_factory import verify_nate_prs as verifier
from librememo import cli, nate_worker, worker


def _make_doc(idx: int, extra: str = "") -> str:
    return (
        f"Document {idx}: Quantitative analysis of structural timber joints under cyclic loading "
        f"demonstrates predictable stiffness retention across seasonal moisture variations. {extra}"
    )


def _mock_score_fn(texts: List[str]) -> List[Dict[str, Any]]:
    out = []
    for i, txt in enumerate(texts):
        if "reject_spam_marker" in txt:
            out.append({
                "score": 1.15,
                "domain": "prose_en",
                "tokens": max(1, len(txt) // 4),
                "binary_probs": {
                    "pass_general_corpus": 0.12,
                    "is_factually_logically_sound": 0.25,
                    "is_junk_ad_boilerplate": 0.85,
                    "is_broken_ocr_or_garbled": 0.02,
                    "is_unsafe_or_toxic_spam": 0.01,
                },
            })
            continue
        # Deterministic score variance across [3.05, 4.45] so distribution sanity passes
        sc = 3.10 + ((i % 5) * 0.30) + (0.05 if len(txt) > 150 else 0.0)
        out.append({
            "score": round(sc, 4),
            "domain": "prose_en",
            "tokens": max(1, len(txt) // 4),
            "binary_probs": {
                "pass_general_corpus": 0.94,
                "is_factually_logically_sound": 0.91,
                "is_junk_ad_boilerplate": 0.02,
                "is_broken_ocr_or_garbled": 0.01,
                "is_unsafe_or_toxic_spam": 0.00,
            },
        })
    return out


def test_cli_detect_hw_nate_and_all_modes(capsys: pytest.CaptureFixture[str]):
    cases = [
        ("Tesla T4,15109,7.5,12", "w4a16_streaming"),
        ("NVIDIA L4,23034,8.9,64", "fp8_w8a8"),
        ("NVIDIA A100-SXM4-40GB,40960,8.0,80", "bf16_dequant"),
        ("NVIDIA GeForce RTX 5090,32607,12.0,64", "nvfp4_sm120"),
        ("CPU Only,0,0.0,16", "cpu_fp32"),
    ]
    for mock_arg, exp_backend in cases:
        rc = cli.detect_hw_main(["--mode", "nate", "--json", "--mock-gpu", mock_arg])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["backend"] == exp_backend

    rc_all = cli.detect_hw_main(["--mode", "all", "--json", "--mock-gpu", "NVIDIA L4,23034,8.9,64"])
    assert rc_all == 0
    all_data = json.loads(capsys.readouterr().out)
    assert "enrich" in all_data
    assert all_data["nate"]["backend"] == "fp8_w8a8"


def test_worker_dispatches_nate_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    mf = {
        "schema_version": 1,
        "units": [{
            "unit_id": "nu_00001",
            "pillar": "code_polyglot",
            "pool_id": "ultradata_stack_v3_py",
            "source_repo": "openbmb/UltraData-Stack-v3-L2",
            "source_revision": "abc123",
            "fmt": "parquet",
            "shard_files": ["shard_0.parquet"],
            "license": "ODC-By-1.0",
            "status": "open",
        }],
    }
    stats = {"active_target_b": 5.0, "by_pillar_b": {"en_stem_sci_edu": 0.125}}
    (tmp_path / "scan_units_manifest.json").write_text(json.dumps(mf), encoding="utf-8")
    (tmp_path / "CORPUS_STATS.json").write_text(json.dumps(stats), encoding="utf-8")

    rc = worker.main(["nate", "--dry-run", "--local-manifest", str(tmp_path), "--work-dir", str(tmp_path / "w")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["picked_unit"]["unit_id"] == "nu_00001"


def test_pick_next_nate_unit_picks_bottleneck_and_respects_locks():
    mf = {
        "units": [
            {"unit_id": "nu_00001", "pillar": "en_stem_sci_edu", "pool_id": "finepdfs_edu_en", "status": "open"},
            {"unit_id": "nu_00002", "pillar": "en_general_web_books", "pool_id": "fineweb_hq_en", "status": "open"},
            {"unit_id": "nu_00003", "pillar": "code_polyglot", "pool_id": "ultradata_stack_v3_py", "status": "open"},
        ]
    }
    stats = {"active_target_b": 5.0, "by_pillar_b": {"en_stem_sci_edu": 0.50, "en_general_web_books": 0.0, "code_polyglot": 0.10}}
    picked = nate_worker.pick_next_nate_unit(mf, stats, locked_units={"nu_00002"}, rng=random.Random(0))
    assert picked is not None
    # nu_00002 is locked; next bottleneck is code_polyglot (0.10 / 0.70 = 14.3% vs en_stem_sci_edu 0.50 / 0.60 = 83.3%)
    assert picked["unit_id"] == "nu_00003"


def test_extract_row_text_enforces_per_row_licenses():
    nemotron_unit = {"pool_id": "nemotron_pt_v2_chat", "format": "chat", "rubric_kind": "reasoning", "min_char_len": 120}
    bad_row = {"license": "CC-BY-SA-4.0", "messages": [{"role": "user", "content": "Hi " * 50}, {"role": "assistant", "content": "Ok " * 50}]}
    good_row = {"license": "CC-BY-4.0", "messages": [{"role": "user", "content": "Explain photosynthesis clearly " * 6}, {"role": "assistant", "content": "Photosynthesis converts light energy into chemical energy " * 4}]}
    assert nate_worker.extract_row_text_from_unit(bad_row, nemotron_unit) is None
    assert nate_worker.extract_row_text_from_unit(good_row, nemotron_unit) is not None

    stack_unit = {"pool_id": "ultradata_stack_v3_py", "format": "document", "rubric_kind": "pretrain", "min_char_len": 120}
    bad_code = {"source_meta": {"file_meta": {"license_type": "permissive", "detected_licenses": ["GPL-3.0"]}}, "text": "def f():\n    return 1\n" * 15}
    good_code = {"source_meta": {"file_meta": {"license_type": "permissive", "detected_licenses": ["MIT"]}}, "text": "def compute_norm(xs):\n    return sum(x * x for x in xs) ** 0.5\n" * 5}
    assert nate_worker.extract_row_text_from_unit(bad_code, stack_unit) is None
    assert nate_worker.extract_row_text_from_unit(good_code, stack_unit) is not None


def test_process_unit_resume_and_verifier_gates(tmp_path: Path):
    # Create local source shard with 40 clean docs + 2 junk docs (keep_rate = 40/42 = 95.24%)
    raw_docs = [{"text": _make_doc(i, extra=f"unique_token_{i}" * 3), "language": "eng_Latn"} for i in range(40)]
    raw_docs.extend([
        {"text": _make_doc(901, extra="reject_spam_marker " * 3), "language": "eng_Latn"},
        {"text": _make_doc(902, extra="reject_spam_marker " * 3), "language": "eng_Latn"},
    ])
    shard_fp = tmp_path / "src_shard.parquet"
    pq.write_table(pa.Table.from_pylist(raw_docs), shard_fp)

    unit = {
        "unit_id": "nu_00010",
        "pillar": "en_general_web_books",
        "pool_id": "fineweb_hq_en",
        "source_repo": "epfml/FineWeb-HQ",
        "source_revision": "deadbeef",
        "fmt": "parquet",
        "shard_files": ["src_shard.parquet"],
        "license": "ODC-By-1.0",
        "domain_profile": "prose_en",
        "format": "document",
        "rubric_kind": "pretrain",
        "min_char_len": 120,
        "lang_hint": "eng_Latn",
        "status": "open",
    }

    work_dir = tmp_path / "work"
    # Pre-seed checkpoint for first 10 docs to verify `--resume` skips them cleanly
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_fp = work_dir / "ckpt_nu_00010.jsonl"
    pre_rows = []
    for i in range(10):
        txt = nate_worker.clean_text_nfkc(raw_docs[i]["text"])
        dh = nate_worker.blake2b_u64(txt)
        r = {
            "id": f"nb3_c_nu_00010_{dh:016x}",
            "origin": "community_v4",
            "pool_id": unit["pool_id"],
            "group": unit["pillar"],
            "source_repo": unit["source_repo"],
            "license": unit["license"],
            "lang": "eng_Latn",
            "text": txt,
            "v4_score": 3.45 + (i % 4) * 0.2,
            "v4_p_pass": 0.92,
            "v4_p_sound": 0.90,
            "v4_p_junk": 0.01,
            "v4_p_ocr": 0.01,
            "v4_p_unsafe": 0.00,
            "v4_domain": "prose_en",
            "judge_version": "v4.0-r2",
            "char_len": len(txt),
            "est_tokens": nate_worker.estimate_tokens_script_aware(txt, "eng_Latn"),
        }
        pre_rows.append(json.dumps({"kept": True, "row": r}))
    ckpt_fp.write_text("\n".join(pre_rows) + "\n", encoding="utf-8")

    scored_calls: List[int] = []

    def _counting_scorer(batch: List[str]) -> List[Dict[str, Any]]:
        scored_calls.append(len(batch))
        return _mock_score_fn(batch)

    out_pq, out_audit, audit = nate_worker.process_nate_unit(
        unit,
        work_dir=work_dir,
        score_fn=_counting_scorer,
        judge_backend="cpu_fp32",
        resume=True,
        batch_docs=16,
        local_root=tmp_path,
    )

    assert sum(scored_calls) == 32  # 10 resumed + 32 newly scored
    assert audit["total_scored"] == 42
    assert audit["total_kept"] == 40
    assert audit["judge_backend"] == "cpu_fp32"
    tbl = pq.read_table(out_pq)
    assert tbl.schema.names == nate_worker.PARQUET_SCHEMA_V3.names

    # PR path allowlist checks (both legacy and contributions/ layouts)
    ok_paths, _ = verifier.check_pr_changed_paths(
        ["contrib_claims/nu_00010.json", "contrib_audits/AUDIT_nu_00010.json", "data/train-contrib-nu_00010.parquet"],
        "nu_00010",
    )
    assert ok_paths is True
    assert verifier.resolve_pr_submission_paths(
        ["contrib_claims/nu_00010.json", "contrib_audits/AUDIT_nu_00010.json", "data/train-contrib-nu_00010.parquet"],
        "nu_00010",
    ) == ("data/train-contrib-nu_00010.parquet", "contrib_audits/AUDIT_nu_00010.json")
    cur_paths = [
        "contributions/nu_00010/AUDIT_nu_00010.json",
        "contributions/nu_00010/train-contrib-nu_00010.parquet",
    ]
    ok_cur_paths, _ = verifier.check_pr_changed_paths(cur_paths, "nu_00010")
    assert ok_cur_paths is True
    assert verifier.resolve_pr_submission_paths(cur_paths, "nu_00010") == (
        "contributions/nu_00010/train-contrib-nu_00010.parquet",
        "contributions/nu_00010/AUDIT_nu_00010.json",
    )
    bad_paths, _ = verifier.check_pr_changed_paths(
        ["data/train-contrib-nu_00010.parquet", "contrib_audits/AUDIT_nu_00010.json", "README.md"],
        "nu_00010",
    )
    assert bad_paths is False

    # Server-side dedup silently strips 4 dupes (10% <= 25%) and passes
    dup_hashes = {nate_worker.blake2b_u64(nate_worker.clean_text_nfkc(raw_docs[k]["text"])) for k in range(4)}
    ok, reason, clean_rows, summary = verifier.verify_nate_submission(
        out_pq, out_audit, unit, seen_hashes=dup_hashes, min_clean_rows=10
    )
    assert ok is True, reason
    assert summary["stripped_dupes"] == 4
    assert len(clean_rows) == 36

    # Reject >25% duplicates
    too_many_dupes = {nate_worker.blake2b_u64(nate_worker.clean_text_nfkc(raw_docs[k]["text"])) for k in range(15)}
    ok_dup, reason_dup, _, _ = verifier.verify_nate_submission(
        out_pq, out_audit, unit, seen_hashes=too_many_dupes, min_clean_rows=10
    )
    assert ok_dup is False
    assert "excessive_duplicates" in reason_dup

    # Reject tampered SHA-256
    tampered_audit = tmp_path / "bad_audit.json"
    tampered_audit.write_text(json.dumps({**audit, "file_sha256": "0" * 64}), encoding="utf-8")
    ok_sha, reason_sha, _, _ = verifier.verify_nate_submission(out_pq, tampered_audit, unit, min_clean_rows=10)
    assert ok_sha is False
    assert "sha256_mismatch" in reason_sha

    # Reject forged constant scores (std <= 0.05)
    forged_rows = tbl.to_pylist()
    for r in forged_rows:
        r["v4_score"] = 3.50
    forged_pq = tmp_path / "forged.parquet"
    pq.write_table(pa.Table.from_pylist(forged_rows, schema=nate_worker.PARQUET_SCHEMA_V3), forged_pq)
    forged_aud = tmp_path / "forged_audit.json"
    forged_aud.write_text(json.dumps({**audit, "file_sha256": nate_worker.file_sha256(forged_pq)}), encoding="utf-8")
    ok_std, reason_std, _, _ = verifier.verify_nate_submission(forged_pq, forged_aud, unit, min_clean_rows=10)
    assert ok_std is False
    assert "degenerate_score_std" in reason_std

    # Ledger & CORPUS_STATS update
    corpus_stats: Dict[str, Any] = {"by_pillar": {"en_general_web_books": 0}, "by_pool": {}, "total_shards": 5, "total_rows": 100}
    manifest = {"summary": {"total_units": 1, "open_units": 1}, "units": [dict(unit)]}
    ledger: Dict[str, Any] = {}
    verifier.apply_verified_unit_updates(
        corpus_stats=corpus_stats,
        manifest=manifest,
        ledger=ledger,
        unit_meta=unit,
        summary=summary,
        contributor_hf="alice",
        display_name="Alice",
    )
    assert manifest["units"][0]["status"] == "done"
    assert manifest["summary"]["open_units"] == 0
    assert corpus_stats["by_pillar"]["en_general_web_books"] == summary["clean_tokens"]
    assert "Alice" in verifier.render_contributors_md(ledger)


def test_verifier_allows_high_purity_keep_rate_and_longctx_min_tokens(tmp_path: Path):
    unit = {
        "unit_id": "nu_00032",
        "pillar": "longctx_and_parallel",
        "pool_id": "finepdfs_longctx_32k",
        "source_repo": "HuggingFaceFW/finepdfs",
        "license": "odc-by",
        "min_char_len": 120,
        "status": "open",
    }
    rows: List[Dict[str, Any]] = []
    # 48 long documents (~6,000 tokens each -> ~288k total tokens >= 250k)
    long_filler = " ".join(f"token{k % 97}" for k in range(4200))
    for i in range(48):
        txt = f"LongCtx document {i}: structural analysis and technical verification report. {long_filler}"
        tok = nate_worker.estimate_tokens_script_aware(txt, "eng_Latn")
        rows.append({
            "id": f"nb3_c_nu_00032_{i:04d}",
            "origin": "community_v4",
            "pool_id": unit["pool_id"],
            "group": unit["pillar"],
            "source_repo": unit["source_repo"],
            "license": unit["license"],
            "lang": "eng_Latn",
            "text": txt,
            "v4_score": 3.20 + (i % 5) * 0.25,
            "v4_p_pass": 0.94,
            "v4_p_sound": 0.91,
            "v4_p_junk": 0.01,
            "v4_p_ocr": 0.01,
            "v4_p_unsafe": 0.00,
            "v4_domain": "prose_en",
            "judge_version": "v4.0-r2",
            "char_len": len(txt),
            "est_tokens": tok,
        })
    pq_path = tmp_path / "train-contrib-nu_00032.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=nate_worker.PARQUET_SCHEMA_V3), pq_path)
    aud_path = tmp_path / "AUDIT_nu_00032.json"
    aud_path.write_text(
        json.dumps({"total_scored": 48, "file_sha256": nate_worker.file_sha256(pq_path)}),
        encoding="utf-8",
    )

    # Passes with keep_rate=1.00 (>= 0.997) and 48 rows (< 500) because clean_tokens >= 250_000
    ok, reason, clean_rows, summary = verifier.verify_nate_submission(
        pq_path,
        aud_path,
        unit,
        min_clean_rows=500,
        min_clean_tokens=250_000,
    )
    assert ok is True, reason
    assert summary["clean_rows"] == 48
    assert summary["clean_tokens"] >= 250_000
    assert summary["keep_rate"] == 1.0

    # High-purity keep_rate=0.997 (350 kept of 351 scored -> 0.9972 > 0.99) passes
    hp_rows: List[Dict[str, Any]] = []
    for i in range(350):
        txt = _make_doc(i, extra=f"Additional verification context sentence number {i} for uniqueness.")
        hp_rows.append({
            "id": f"nb3_c_nu_00019_{i:04d}",
            "origin": "community_v4",
            "pool_id": unit["pool_id"],
            "group": unit["pillar"],
            "source_repo": unit["source_repo"],
            "license": unit["license"],
            "lang": "eng_Latn",
            "text": txt,
            "v4_score": 3.50 + (i % 5) * 0.25,
            "v4_p_pass": 0.95,
            "v4_p_sound": 0.93,
            "v4_p_junk": 0.01,
            "v4_p_ocr": 0.01,
            "v4_p_unsafe": 0.00,
            "v4_domain": "prose_en",
            "judge_version": "v4.0-r2",
            "char_len": len(txt),
            "est_tokens": nate_worker.estimate_tokens_script_aware(txt, "eng_Latn"),
        })
    hp_pq_path = tmp_path / "train-contrib-hp.parquet"
    pq.write_table(pa.Table.from_pylist(hp_rows, schema=nate_worker.PARQUET_SCHEMA_V3), hp_pq_path)
    hp_aud_path = tmp_path / "AUDIT_high_purity.json"
    hp_aud_path.write_text(
        json.dumps({"total_scored": 351, "file_sha256": nate_worker.file_sha256(hp_pq_path)}),
        encoding="utf-8",
    )
    ok_hp, reason_hp, _, hp_summary = verifier.verify_nate_submission(
        hp_pq_path,
        hp_aud_path,
        unit,
        min_clean_rows=300,
        min_clean_tokens=250_000,
    )
    assert ok_hp is True, reason_hp
    assert hp_summary["keep_rate"] > 0.99

    # Still rejects < 500 rows when clean_tokens < 250_000
    ok_small, reason_small, _, _ = verifier.verify_nate_submission(
        pq_path,
        aud_path,
        unit,
        min_clean_rows=500,
        min_clean_tokens=10_000_000,
    )
    assert ok_small is False
    assert "too_few_clean_rows" in reason_small

    # Float32 round-trip boundary (2.80 -> 2.799999952316284) & 40% v2_exclude_hashes strip pass
    hp_rows[0]["v4_score"] = 2.80
    pq.write_table(pa.Table.from_pylist(hp_rows, schema=nate_worker.PARQUET_SCHEMA_V3), hp_pq_path)
    hp_aud_path.write_text(
        json.dumps({"total_scored": 351, "file_sha256": nate_worker.file_sha256(hp_pq_path)}),
        encoding="utf-8",
    )
    v2_excl_40pct = {nate_worker.blake2b_u64(hp_rows[i]["text"]) for i in range(140)}  # 40% of 350
    ok_v2, reason_v2, clean_v2, sum_v2 = verifier.verify_nate_submission(
        hp_pq_path,
        hp_aud_path,
        unit,
        v2_exclude_hashes=v2_excl_40pct,
        min_clean_rows=200,
        min_clean_tokens=250_000,
    )
    assert ok_v2 is True, reason_v2
    assert sum_v2["stripped_v2_excl"] == 140
    assert sum_v2["stripped_seen_dupes"] == 0
    assert len(clean_v2) == 210

    # >25% seen_hashes dupes still rejects
    seen_30pct = {nate_worker.blake2b_u64(hp_rows[i]["text"]) for i in range(105)}
    ok_seen, reason_seen, _, _ = verifier.verify_nate_submission(
        hp_pq_path,
        hp_aud_path,
        unit,
        seen_hashes=seen_30pct,
        min_clean_rows=200,
        min_clean_tokens=250_000,
    )
    assert ok_seen is False
    assert "excessive_duplicates" in reason_seen


def test_minter_prioritizes_bottleneck_and_excludes_banned():
    sources = list(minter.DEFAULT_PHASE1_POOL_SOURCES) + [{
        "pool_id": "ultrafineweb_l3_en",
        "pillar": "en_general_web_books",
        "source_repo": "openbmb/Ultra-FineWeb-L3",
        "license": "other",
        "fmt": "parquet",
        "subpaths": ["data"],
    }]
    stats = {
        "repo_id": "arvedo/nate-base-v3",
        "active_target_b": 5.0,
        "by_pillar_b": {"en_stem_sci_edu": 0.125},
    }
    mf = minter.mint_units_from_sources(
        sources,
        stats,
        shard_lookup_fn=lambda src: ("rev123", [(src["subpaths"][0], f"{src['subpaths'][0]}/000.parquet", 40_000_000)]),
        units_per_pillar=1,
    )
    assert mf["summary"]["total_units"] == 8
    assert mf["units"][0]["pillar"] == "en_general_web_books"  # #1 Bottleneck comes first
    assert all(u["pool_id"] != "ultrafineweb_l3_en" for u in mf["units"])
    assert all(u["format"] not in ("chat", "tool") for u in mf["units"])


def test_zero_internal_brands_or_secrets_in_new_files():
    forbidden = ("Chatti", "Renate", "Herkules", "Konklusiv", "ai_suite", "192.168.", "BSFZ", "GoBD")
    paths = [
        REPO_ROOT / "src" / "librememo" / "nate_worker.py",
        REPO_ROOT / "src" / "librememo" / "cli.py",
        REPO_ROOT / "scripts" / "render_progress_svg.py",
        REPO_ROOT / "scripts" / "update_progress.py",
        REPO_ROOT / "distributed_factory" / "mint_nate_scan_units.py",
        REPO_ROOT / "distributed_factory" / "verify_nate_prs.py",
        REPO_ROOT / "notebooks" / "Nate_V3_Colab_Contributor.ipynb",
    ]
    for fp in paths:
        txt = fp.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok.lower() not in txt.lower(), f"Forbidden token {tok!r} found in {fp}"


def test_verifier_blocks_disallowed_backend_and_collapsed_distributions(tmp_path: Path):
    unit = {
        "unit_id": "nu_00199",
        "pillar": "math_pretrain",
        "pool_id": "swallow_math_v2",
        "source_repo": "tokyotech-llm/swallow-math-v2",
        "license": "apache-2.0",
        "min_char_len": 120,
        "status": "open",
    }
    rows: List[Dict[str, Any]] = []
    for i in range(60):
        txt = _make_doc(i, extra=f"Collapsed backend verification sample {i} with distinct seed {i * 7}.")
        rows.append({
            "id": f"nb3_c_nu_00199_{i:04d}",
            "origin": "community_v4",
            "pool_id": unit["pool_id"],
            "group": unit["pillar"],
            "source_repo": unit["source_repo"],
            "license": unit["license"],
            "lang": "eng_Latn",
            "text": txt,
            "v4_score": 4.70 + (i % 3) * 0.05,  # std = 0.041 < 0.12
            "v4_p_pass": 0.85,
            "v4_p_sound": 0.99,
            "v4_p_junk": 0.00,
            "v4_p_ocr": 0.01,
            "v4_p_unsafe": 0.02,
            "v4_domain": "math",
            "judge_version": "v4.0-r2",
            "char_len": len(txt),
            "est_tokens": nate_worker.estimate_tokens_script_aware(txt, "eng_Latn"),
        })
    pq_path = tmp_path / "train-contrib-nu_00199.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=nate_worker.PARQUET_SCHEMA_V3), pq_path)
    sha = nate_worker.file_sha256(pq_path)

    # 1. Disallowed backend rejected when allowlist is enforced
    aud_fp = tmp_path / "AUDIT_nu_00199.json"
    aud_fp.write_text(json.dumps({"total_scored": 100, "file_sha256": sha, "judge_backend": "bf16_dequant"}), encoding="utf-8")
    ok_bk, r_bk, _, _ = verifier.verify_nate_submission(
        pq_path, aud_fp, unit, allowed_backends=("nvfp4_sm120",), min_clean_rows=10
    )
    assert ok_bk is False
    assert r_bk == "disallowed_judge_backend:bf16_dequant"

    # 2. Low std collapse (< 0.12 for >= 50 rows) rejected even if backend allowed
    aud_fp.write_text(json.dumps({"total_scored": 100, "file_sha256": sha, "judge_backend": "nvfp4_sm120"}), encoding="utf-8")
    ok_std, r_std, _, _ = verifier.verify_nate_submission(
        pq_path, aud_fp, unit, allowed_backends=("nvfp4_sm120",), min_clean_rows=10
    )
    assert ok_std is False
    assert r_std.startswith("degenerate_score_std:")

    # 3. High mean (>4.60) + moderate low std (<0.15) collapse rejected
    for i, r in enumerate(rows):
        r["v4_score"] = 4.65 if (i % 2 == 0) else 4.90  # mean=4.775, std=0.125
    pq.write_table(pa.Table.from_pylist(rows, schema=nate_worker.PARQUET_SCHEMA_V3), pq_path)
    sha2 = nate_worker.file_sha256(pq_path)
    aud_fp.write_text(json.dumps({"total_scored": 100, "file_sha256": sha2, "judge_backend": "nvfp4_sm120"}), encoding="utf-8")
    ok_hi, r_hi, _, _ = verifier.verify_nate_submission(
        pq_path, aud_fp, unit, allowed_backends=("nvfp4_sm120",), min_clean_rows=10
    )
    assert ok_hi is False
    assert r_hi.startswith("collapsed_high_score_dist:")

    # 4. Pathological unsafe_spam-only reject collapse rejected even when score std is healthy
    for i, r in enumerate(rows):
        r["v4_score"] = 3.20 + (i % 5) * 0.35
    pq.write_table(pa.Table.from_pylist(rows, schema=nate_worker.PARQUET_SCHEMA_V3), pq_path)
    sha3 = nate_worker.file_sha256(pq_path)
    aud_fp.write_text(
        json.dumps({
            "total_scored": 1010,
            "file_sha256": sha3,
            "judge_backend": "nvfp4_sm120",
            "reject_reasons": {"unsafe_spam": 900, "broken_ocr": 48, "low_v4_p_pass": 2},
        }),
        encoding="utf-8",
    )
    ok_un, r_un, _, _ = verifier.verify_nate_submission(
        pq_path, aud_fp, unit, allowed_backends=("nvfp4_sm120",), min_clean_rows=10
    )
    assert ok_un is False
    assert r_un.startswith("collapsed_unsafe_spam_rejects:")
