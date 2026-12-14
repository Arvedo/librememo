"""Unit tests for pure-stdlib SVG progress graphics and 4-segment checkpoint math."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.render_progress_svg import (
    LIBREMEMO_10B_MACRO_SHARES,
    NATE_V3_RECOMMENDED_50B_SHARES,
    compute_composition_metrics,
    extract_payload_sha256,
    render_librememo_svg,
    render_nate_v3_svg,
    write_svg_if_changed,
)


def test_composition_metrics_nate_v3_phase1_bottleneck_and_invariants():
    collected = {k: 0.0 for k, _, _ in NATE_V3_RECOMMENDED_50B_SHARES}
    collected["en_stem_sci_edu"] = 0.125  # 125M out of 600M (20.83% of 5B target)

    m = compute_composition_metrics(NATE_V3_RECOMMENDED_50B_SHARES, collected, total_target=5.0)

    assert pytest.approx(m["total_collected"], abs=1e-9) == 0.125
    assert pytest.approx(m["usable_ckpt_total"], abs=1e-9) == 0.125
    assert pytest.approx(m["ckpt_fill_pct"], abs=1e-6) == 2.5
    assert pytest.approx(m["balanced_now"], abs=1e-9) == 0.0
    assert pytest.approx(m["balanced_pct"], abs=1e-9) == 0.0
    # Tied at 0.0% across 9 empty pillars -> tie-break by largest weight (18% en_general_web_books)
    assert m["bottleneck_key"] == "en_general_web_books"

    for cat in m["categories"]:
        assert pytest.approx(cat["balanced"] + cat["banked"] + cat["needed"], abs=1e-9) == cat["target"]
        assert pytest.approx(cat["balanced"] + cat["banked"], abs=1e-9) == cat["usable_ckpt"]
        assert pytest.approx(cat["usable_ckpt"] + cat["overflow"], abs=1e-9) == cat["collected"]


def test_composition_metrics_librememo_10b_overflow_and_balanced_mix():
    collected = {"specialist": 5.53, "nate_base": 4.20}
    m = compute_composition_metrics(LIBREMEMO_10B_MACRO_SHARES, collected, total_target=10.0)

    # Targets: specialist=6.16B, nate_base=3.84B
    by_k = {c["key"]: c for c in m["categories"]}
    assert pytest.approx(by_k["specialist"]["target"], abs=1e-6) == 6.16
    assert pytest.approx(by_k["nate_base"]["target"], abs=1e-6) == 3.84
    assert pytest.approx(by_k["nate_base"]["overflow"], abs=1e-6) == 0.36
    assert pytest.approx(by_k["specialist"]["overflow"], abs=1e-6) == 0.0

    # Min fill ratio = 5.53 / 6.16 = 0.897727... -> B_now = 8.97727B (89.77%)
    expected_b_now = 10.0 * (5.53 / 6.16)
    assert pytest.approx(m["balanced_now"], abs=1e-5) == expected_b_now
    assert pytest.approx(m["usable_ckpt_total"], abs=1e-6) == 5.53 + 3.84
    assert m["bottleneck_key"] == "specialist"
    assert m["balanced_pct"] <= m["ckpt_fill_pct"] <= m["raw_fill_pct"]


def test_composition_metrics_full_saturation_and_multi_checkpoint():
    weights = {"a": 0.6, "b": 0.4}
    for total_t in (50.0, 100.0, 250.0):
        m = compute_composition_metrics(weights, {"a": total_t * 0.7, "b": total_t * 0.5}, total_target=total_t)
        assert pytest.approx(m["balanced_now"], abs=1e-6) == total_t
        assert pytest.approx(m["balanced_pct"], abs=1e-6) == 100.0
        assert pytest.approx(m["ckpt_fill_pct"], abs=1e-6) == 100.0
        assert pytest.approx(m["banked_total"], abs=1e-6) == 0.0
        assert pytest.approx(m["overflow_total"], abs=1e-6) == total_t * 0.2


def test_render_svgs_valid_xml_styling_and_hash_gate(tmp_path: Path):
    collected_v3 = {k: 0.0 for k, _, _ in NATE_V3_RECOMMENDED_50B_SHARES}
    collected_v3["en_stem_sci_edu"] = 0.125
    svg1 = render_nate_v3_svg(
        collected_by_pillar=collected_v3,
        active_target_b=5.0,
        updated_utc="2026-12-12 18:00 UTC",
        total_shards=5,
        total_rows=137174,
        admitted_pools=83,
    )
    svg2 = render_nate_v3_svg(
        collected_by_pillar=collected_v3,
        active_target_b=5.0,
        updated_utc="2026-12-12 23:59 UTC",
        total_shards=5,
        total_rows=137174,
        admitted_pools=83,
    )

    root = ET.fromstring(svg1)
    assert root.tag.endswith("svg")
    assert "#06840D" in svg1
    assert "#E5E7EB" in svg1
    assert "hatch_banked" in svg1
    assert "#1 Bottleneck" in svg1
    assert "5B [Active]" in svg1
    assert "nate-contribute" in svg1
    assert 'clipPath id="card_clip"' in svg1
    assert 'clip-path="url(#card_clip)"' in svg1
    assert 'height="6.0" rx="3.0" fill="#06840D"' not in svg1
    assert "0.125B / 5B Phase 1" in svg1
    assert "0.125B / 0.60B (20.8%)" in svg1
    assert extract_payload_sha256(svg1) == extract_payload_sha256(svg2)

    out_svg = tmp_path / "progress_nate_v3.svg"
    assert write_svg_if_changed(out_svg, svg1) is True
    # Timestamp-only update must be skipped
    assert write_svg_if_changed(out_svg, svg2) is False
    assert "2026-12-12 18:00 UTC" in out_svg.read_text(encoding="utf-8")

    # Numeric change triggers rewrite
    collected_v3["code_polyglot"] = 0.25
    svg3 = render_nate_v3_svg(
        collected_by_pillar=collected_v3,
        active_target_b=5.0,
        updated_utc="2026-12-12 23:59 UTC",
        total_shards=6,
        total_rows=150000,
        admitted_pools=83,
    )
    assert extract_payload_sha256(svg3) != extract_payload_sha256(svg1)
    assert write_svg_if_changed(out_svg, svg3) is True

    lm_svg = render_librememo_svg(
        specialist_b=5.53,
        nate_base_b=4.20,
        factory_b=5.68,
        enr_units_merged=0,
        enr_total_units=120,
        packed_b=8.00,
        trained_b=5.89,
        active_target_b=10.0,
        updated_utc="2026-12-12 18:00 UTC",
    )
    lm_root = ET.fromstring(lm_svg)
    assert lm_root.tag.endswith("svg")
    assert "10B Preview [Active]" in lm_svg
    assert "+0.36B Next" in lm_svg
    assert "#7C3AED" in lm_svg
    assert "#1 Sub-Stream Bottleneck" in lm_svg
    assert 'clipPath id="card_clip"' in lm_svg
    assert 'clip-path="url(#card_clip)"' in lm_svg
    assert 'height="6.0" rx="3.0" fill="#06840D"' not in lm_svg


def test_render_distribution_and_ecosystem_pipeline_updates():
    from scripts.update_progress import (
        _render_training_data_distribution_svg,
        _strip_utc_lines,
        _update_ecosystem_pipeline_svg,
    )

    stats = {
        "clean_specialist_rows": 1000,
        "clean_specialist_est_tokens_b": 2.5,
        "specialist_shards": 10,
        "source_packages_included": 3000,
        "by_op": {"NATURAL": 600, "TITLE": 400},
        "by_language": {"en": 700, "de": 300},
    }
    dist1 = _render_training_data_distribution_svg(
        stats,
        fallback_rows=1000,
        fallback_tok_b=2.5,
        fallback_shards=10,
        fallback_pkgs=3000,
        stats_updated="2026-12-12 18:31 UTC",
    )
    dist2 = _render_training_data_distribution_svg(
        stats,
        fallback_rows=1000,
        fallback_tok_b=2.5,
        fallback_shards=10,
        fallback_pkgs=3000,
        stats_updated="2026-12-12 23:59 UTC",
    )
    assert ET.fromstring(dist1).tag.endswith("svg")
    assert "Public Clean Specialist Split — 1,000 Rows across 2 Languages" in dist1
    assert "NATURAL" in dist1 and "TITLE" in dist1
    assert _strip_utc_lines(dist1) == _strip_utc_lines(dist2)

    eco_path = REPO_ROOT / "docs" / "assets" / "ecosystem_pipeline.svg"
    updated_eco = _update_ecosystem_pipeline_svg(
        eco_path.read_text(encoding="utf-8"),
        nate_v2_b=4.20,
        v2_shards=188,
        packed_batches=8,
        v3_shards=5,
        v3_tokens_b=0.13,
        spec_b=5.53,
        spec_rows=2695111,
        spec_shards=18,
        packed_b=8.00,
        trained_b=6.29,
    )
    assert ET.fromstring(updated_eco).tag.endswith("svg")
    assert "Pretraining: 6.29B / 10B preview" in updated_eco
    assert "50B target · 5 shards (0.13B)" in updated_eco


def test_render_synth_factory_svg_and_hash_stability():
    from scripts.render_progress_svg import extract_payload_sha256, render_synth_factory_svg

    svg1 = render_synth_factory_svg(
        std_done=6886,
        std_total=7045,
        long_done=598,
        long_total=1376,
        ultra_done=85,
        ultra_total=897,
        enr_done=8,
        enr_total=120,
        factory_b=6.58,
        factory_rows=2985362,
        n_contributors=3,
        enr_rows_accepted=1551,
        enr_unit_rows=30000,
        updated_utc="2026-12-14 01:00 UTC",
    )
    svg2 = render_synth_factory_svg(
        std_done=6886,
        std_total=7045,
        long_done=598,
        long_total=1376,
        ultra_done=85,
        ultra_total=897,
        enr_done=8,
        enr_total=120,
        factory_b=6.58,
        factory_rows=2985362,
        n_contributors=3,
        enr_rows_accepted=1551,
        enr_unit_rows=30000,
        updated_utc="2026-12-14 07:00 UTC",
    )
    root = ET.fromstring(svg1)
    assert root.tag.endswith("svg")
    assert extract_payload_sha256(svg1) == extract_payload_sha256(svg2)
    assert "arvedo/librememo-v2-synth-factory" in svg1
    assert "6,886 / 7,045 pkgs (97.7%)" in svg1
    assert "85 / 897 pkgs (9.5%)" in svg1
    assert "8 / 120 units (6.7%)" in svg1
    assert "Wave-8B Blind Enrichment" in svg1
    assert "#1 Bottleneck" in svg1

    svg_ultra_bn = render_synth_factory_svg(
        std_done=6886,
        std_total=7045,
        long_done=598,
        long_total=1376,
        ultra_done=85,
        ultra_total=897,
        enr_done=100,
        enr_total=120,
        factory_b=6.58,
        factory_rows=2985362,
        n_contributors=3,
        updated_utc="2026-12-14 01:00 UTC",
    )
    assert ET.fromstring(svg_ultra_bn).tag.endswith("svg")
    assert "Ultra-LongCtx (32k-110k ctx)" in svg_ultra_bn


def _assert_no_header_title_pill_overlap(svg_text: str) -> None:
    """Verify the top-left header title cannot collide with right-aligned ladder pills."""
    root = ET.fromstring(svg_text)
    ns = "{http://www.w3.org/2000/svg}"
    title_el = next(
        el
        for el in root.findall(f"{ns}text")
        if el.attrib.get("x") == "36.0" and el.attrib.get("y") == "44.0"
    )
    title_txt = title_el.text or ""
    font_size = float(title_el.attrib["font-size"])
    # Conservative upper bound for bold sans-serif glyph advance (~0.60 * font_size per char)
    est_title_right = 36.0 + len(title_txt) * font_size * 0.60
    pill_xs = [
        float(el.attrib["x"])
        for el in root.findall(f"{ns}rect")
        if el.attrib.get("y") == "22.0" and el.attrib.get("height") == "24.0"
    ]
    assert pill_xs, "Expected header ladder pills at y=22.0"
    assert est_title_right + 24.0 <= min(pill_xs), (
        f"Header title {title_txt!r} (est right={est_title_right:.1f}) overlaps "
        f"leftmost pill at x={min(pill_xs):.1f}"
    )


def test_header_no_overlap_and_librememo_30b_auto_advance():
    from scripts.render_progress_svg import (
        render_synth_factory_svg,
        select_librememo_target_and_shares,
    )

    # 1. Must STAY on 10B Preview when est. data >= 10B but packed_b < 10B or trained_b < 10B
    target_pending, shares_pending = select_librememo_target_and_shares(
        specialist_b=6.343,
        nate_base_b=4.343,
        packed_b=9.00,
        trained_b=8.39,
    )
    assert target_pending == 10.0
    lm_pending = render_librememo_svg(
        specialist_b=6.343,
        nate_base_b=4.343,
        factory_b=6.639,
        enr_units_merged=37,
        enr_total_units=120,
        packed_b=9.00,
        trained_b=8.39,
        active_target_b=target_pending,
        macro_shares=shares_pending,
        updated_utc="2026-12-14 13:20 UTC",
    )
    assert "10B Preview [Active]" in lm_pending
    assert "9 / 10 Batches" in lm_pending
    assert "10B Preview ✓" not in lm_pending
    assert "30B [Active]" not in lm_pending
    assert "Target Reached" not in lm_pending
    _assert_no_header_title_pill_overlap(lm_pending)

    # 2. Auto-advance from 10B Preview -> 30B ONLY once collected, packed >= 10B, AND trained >= 10B
    target_b, shares = select_librememo_target_and_shares(
        specialist_b=6.343,
        nate_base_b=4.343,
        packed_b=10.0,
        trained_b=10.0,
    )
    assert target_b == 30.0
    lm_30b = render_librememo_svg(
        specialist_b=6.343,
        nate_base_b=4.343,
        factory_b=6.58,
        enr_units_merged=37,
        enr_total_units=120,
        packed_b=10.00,
        trained_b=10.00,
        active_target_b=target_b,
        macro_shares=shares,
        updated_utc="2026-12-14 13:20 UTC",
    )
    assert "30B [Active]" in lm_30b
    assert "10B Preview ✓" in lm_30b
    assert "6.34B / 23.63B (26.8%)" in lm_30b
    assert "of 23.63B)" in lm_30b
    assert "of 6.16B)" not in lm_30b
    assert "#1 Bottleneck — Contribute Here" in lm_30b
    _assert_no_header_title_pill_overlap(lm_30b)

    # 3. Defensive guard: explicitly saturated 10B target shows Target Reached ONLY when packed & trained >= 10B
    lm_10b_sat = render_librememo_svg(
        specialist_b=6.343,
        nate_base_b=4.20,
        factory_b=6.58,
        enr_units_merged=9,
        enr_total_units=120,
        packed_b=10.00,
        trained_b=10.00,
        active_target_b=10.0,
        updated_utc="2026-12-14 01:45 UTC",
    )
    assert "Target Reached" in lm_10b_sat
    assert "#1 Bottleneck — Contribute Here" not in lm_10b_sat
    _assert_no_header_title_pill_overlap(lm_10b_sat)

    # 3. Synth factory header must have generous clearance from right-aligned pills
    sf_svg = render_synth_factory_svg(
        std_done=6886,
        std_total=7045,
        long_done=598,
        long_total=1376,
        ultra_done=85,
        ultra_total=897,
        enr_done=9,
        enr_total=120,
        factory_b=6.58,
        factory_rows=2985362,
        n_contributors=3,
        enr_rows_accepted=1750,
        enr_unit_rows=30000,
        updated_utc="2026-12-14 01:45 UTC",
    )
    _assert_no_header_title_pill_overlap(sf_svg)

    # 4. Nate-v3 header must also have generous clearance
    nv3_svg = render_nate_v3_svg(
        collected_by_pillar={k: 0.0 for k, _, _ in NATE_V3_RECOMMENDED_50B_SHARES},
        active_target_b=5.0,
        updated_utc="2026-12-14 01:45 UTC",
    )
    _assert_no_header_title_pill_overlap(nv3_svg)


