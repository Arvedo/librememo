#!/usr/bin/env python3
"""Pure-stdlib SVG progress graphic renderer for `arvedo/nate-base-v3` and LibreMemo V2.

Zero third-party dependencies (no matplotlib, no Pillow) so GitHub Actions cron
can regenerate `docs/assets/progress_*.svg` cleanly with only stdlib + `huggingface_hub`.

Implements exact 4-segment checkpoint composition mathematics:
  1. Balanced Mix Now (`b_i = w_i * B_now`) — solid cdemy Green (`#06840D`)
  2. Banked / Ready Once Bottleneck Catches Up (`u_i - b_i`) — diagonal-hatched Sky/Teal (`#0369A1`)
  3. Still Needed for Checkpoint (`max(0, target_i - c_i)`) — neutral track (`#E5E7EB`)
  4. Overflow (`max(0, c_i - target_i)`) — compact Violet (`#7C3AED`) `+X.XXB` pill past 100%
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_FONT_SANS = "Roboto, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"
_FONT_MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"

_COLOR_GREEN = "#06840D"
_COLOR_GREEN_BG = "#EEF9F0"
_COLOR_GREEN_BORDER = "#A6DDA9"
_COLOR_BANKED = "#0369A1"
_COLOR_BANKED_BG = "#F0F9FF"
_COLOR_BANKED_BORDER = "#BAE6FD"
_COLOR_TRACK = "#E5E7EB"
_COLOR_OVERFLOW = "#7C3AED"
_COLOR_OVERFLOW_BG = "#F5F3FF"
_COLOR_OVERFLOW_BORDER = "#DDD6FE"
_COLOR_BOTTLENECK_TEXT = "#B91C1C"
_COLOR_BOTTLENECK_BG = "#FEF2F2"
_COLOR_BOTTLENECK_BORDER = "#FCA5A5"
_COLOR_AMBER = "#B45309"

_PAYLOAD_HASH_RE = re.compile(r"<!--\s*payload_sha256:([0-9a-f]{16,64})\s*-->")

# Canonical 10-pillar taxonomy: recommended 50B targets (18/12/13/13/4/14/9/6/6/5)
NATE_V3_RECOMMENDED_50B_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("en_general_web_books", "EN General Web & Books", 0.18),
    ("en_stem_sci_edu", "EN STEM, Sci & Edu", 0.12),
    ("eu_major_prose", "EU Major Prose (DE + EU6)", 0.13),
    ("global_multi_prose", "Global Multi (ZH + 22 Langs)", 0.13),
    ("finance_legal_business", "Finance, Legal & Business", 0.04),
    ("code_polyglot", "Code Polyglot (Py + 10 Langs)", 0.14),
    ("math_pretrain", "Math Pretraining", 0.09),
    ("chat_instruct_multi", "Chat & Instruct (Multi-Lang)", 0.06),
    ("reasoning_cot_tools", "Reasoning CoT & Tools", 0.06),
    ("longctx_and_parallel", "LongCtx (>=32K) & Bitext", 0.05),
)

NATE_V3_LOCKED_50B_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("en_general_web_books", "EN General Web & Books", 0.16),
    ("en_stem_sci_edu", "EN STEM, Sci & Edu", 0.12),
    ("eu_major_prose", "EU Major Prose (DE + EU6)", 0.13),
    ("global_multi_prose", "Global Multi (ZH + 22 Langs)", 0.13),
    ("finance_legal_business", "Finance, Legal & Business", 0.05),
    ("code_polyglot", "Code Polyglot (Py + 10 Langs)", 0.14),
    ("math_pretrain", "Math Pretraining", 0.09),
    ("chat_instruct_multi", "Chat & Instruct (Multi-Lang)", 0.07),
    ("reasoning_cot_tools", "Reasoning CoT & Tools", 0.06),
    ("longctx_and_parallel", "LongCtx (>=32K) & Bitext", 0.05),
)

LIBREMEMO_10B_MACRO_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("specialist", "Specialist (Memory + Title)", 0.616),
    ("nate_base", "Nate Base (Multi + STEM)", 0.384),
)

LIBREMEMO_30B_MACRO_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("specialist", "Specialist (Memory + Title)", 23.63 / 30.0),
    ("nate_base", "Nate Base (Multi + STEM)", 6.37 / 30.0),
)

LIBREMEMO_60B_MACRO_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("specialist", "Specialist (Memory + Title)", 49.58 / 60.0),
    ("nate_base", "Nate Base (Multi + STEM)", 10.42 / 60.0),
)

LIBREMEMO_90B_MACRO_SHARES: Tuple[Tuple[str, str, float], ...] = (
    ("specialist", "Specialist (Memory + Title)", 75.53 / 90.0),
    ("nate_base", "Nate Base (Multi + STEM)", 14.47 / 90.0),
)

LIBREMEMO_MILESTONE_LADDER: Tuple[Tuple[float, Tuple[Tuple[str, str, float], ...]], ...] = (
    (10.0, LIBREMEMO_10B_MACRO_SHARES),
    (30.0, LIBREMEMO_30B_MACRO_SHARES),
    (60.0, LIBREMEMO_60B_MACRO_SHARES),
    (90.0, LIBREMEMO_90B_MACRO_SHARES),
)


def librememo_shares_for_target(target_b: float) -> Tuple[Tuple[str, str, float], ...]:
    """Return canonical macro shares for a LibreMemo V2 milestone (`10B`, `30B`, `60B`, `90B`)."""
    for milestone_b, shares in LIBREMEMO_MILESTONE_LADDER:
        if abs(float(target_b) - milestone_b) < 0.5:
            return shares
    return LIBREMEMO_30B_MACRO_SHARES if float(target_b) > 15.0 else LIBREMEMO_10B_MACRO_SHARES


def select_librememo_target_and_shares(
    specialist_b: float,
    nate_base_b: float,
    *,
    packed_b: Optional[float] = None,
    trained_b: Optional[float] = None,
) -> Tuple[float, Tuple[Tuple[str, str, float], ...]]:
    """Advance to the first LibreMemo milestone not yet fully collected, packed, AND trained."""
    collected = {"specialist": float(specialist_b), "nate_base": float(nate_base_b)}
    for milestone_b, shares in LIBREMEMO_MILESTONE_LADDER:
        m = compute_composition_metrics(shares, collected, milestone_b)
        data_ready = m["balanced_pct"] >= 99.999
        packed_ready = packed_b is None or float(packed_b) >= milestone_b - 1e-6
        trained_ready = trained_b is None or float(trained_b) >= milestone_b - 1e-6
        if not (data_ready and packed_ready and trained_ready):
            return milestone_b, shares
    return LIBREMEMO_MILESTONE_LADDER[-1]


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_b(val: float, *, signed: bool = False) -> str:
    """Format a token value in billions cleanly (e.g., `0.125B`, `6.16B`, `+0.36B`)."""
    prefix = "+" if (signed and val >= 0) else ""
    if abs(val) >= 100.0:
        return f"{prefix}{val:.1f}B"
    if abs(val) > 0.0 and abs(val) < 0.01:
        return f"{prefix}{val * 1000.0:.1f}M"
    if 0.01 <= abs(val) < 0.25 and abs(val * 100.0 - round(val * 100.0)) >= 0.05:
        return f"{prefix}{val:.3f}B"
    return f"{prefix}{val:.2f}B"


def _normalize_targets(
    targets: Union[
        Mapping[str, float],
        Sequence[Tuple[str, str, float]],
        Sequence[Tuple[str, float]],
        Sequence[Mapping[str, Any]],
    ]
) -> List[Tuple[str, str, float]]:
    items: List[Tuple[str, str, float]] = []
    if isinstance(targets, Mapping):
        for k, w in targets.items():
            items.append((str(k), str(k), float(w)))
    else:
        for entry in targets:
            if isinstance(entry, Mapping):
                k = str(entry["key"])
                lbl = str(entry.get("label") or k)
                w = float(entry["weight"])
                items.append((k, lbl, w))
            elif len(entry) == 3:
                k, lbl, w = entry  # type: ignore[misc]
                items.append((str(k), str(lbl), float(w)))
            elif len(entry) == 2:
                k, w = entry  # type: ignore[misc]
                items.append((str(k), str(k), float(w)))
            else:
                raise ValueError(f"Unsupported target entry: {entry!r}")

    if not items:
        raise ValueError("targets must not be empty")
    total_w = sum(w for _, _, w in items)
    if total_w <= 0.0:
        raise ValueError(f"Sum of target weights must be > 0, got {total_w}")
    if any(w <= 0.0 for _, _, w in items):
        raise ValueError("All category weights must be strictly positive (> 0)")
    if abs(total_w - 1.0) > 1e-6:
        items = [(k, lbl, w / total_w) for k, lbl, w in items]
    return items


def compute_composition_metrics(
    targets: Union[
        Mapping[str, float],
        Sequence[Tuple[str, str, float]],
        Sequence[Tuple[str, float]],
        Sequence[Mapping[str, Any]],
    ],
    collected: Mapping[str, float],
    total_target: float,
) -> Dict[str, Any]:
    """Compute exact 4-segment checkpoint composition math for any target `T > 0`.

    Invariants preserved for every category `i`:
      - `target_i = w_i * T`
      - `r_i = c_i / target_i`
      - `u_i = min(c_i, target_i)`
      - `B_now = min(T, T * min_j(r_j))`, `P_bal = (B_now / T) * 100`
      - `b_i = w_i * B_now`
      - `banked_i = u_i - b_i`
      - `needed_i = max(0, target_i - c_i)`
      - `overflow_i = max(0, c_i - target_i)`
      - `b_i + banked_i + needed_i == target_i`
    """
    T = float(total_target)
    if T <= 0.0:
        raise ValueError(f"total_target must be > 0, got {total_target}")

    norm_targets = _normalize_targets(targets)

    prelim: List[Dict[str, Any]] = []
    min_ratio = float("inf")
    total_collected = 0.0
    usable_ckpt_total = 0.0
    overflow_total = 0.0

    for idx, (key, label, w) in enumerate(norm_targets):
        c_i = max(0.0, float(collected.get(key, 0.0) or 0.0))
        target_i = w * T
        r_i = c_i / target_i if target_i > 0.0 else 0.0
        u_i = min(c_i, target_i)
        needed_i = max(0.0, target_i - c_i)
        overflow_i = max(0.0, c_i - target_i)

        min_ratio = min(min_ratio, r_i)
        total_collected += c_i
        usable_ckpt_total += u_i
        overflow_total += overflow_i

        prelim.append({
            "index": idx,
            "key": key,
            "label": label,
            "weight": w,
            "target": target_i,
            "collected": c_i,
            "fill_ratio": r_i,
            "fill_pct": r_i * 100.0,
            "usable_ckpt": u_i,
            "needed": needed_i,
            "overflow": overflow_i,
        })

    B_now = min(T, T * min_ratio)
    P_bal = (B_now / T) * 100.0
    P_ckpt = (usable_ckpt_total / T) * 100.0
    raw_fill_pct = (total_collected / T) * 100.0

    bottleneck = min(prelim, key=lambda r: (round(r["fill_ratio"], 12), -r["weight"], r["index"]))
    bottleneck_key = bottleneck["key"]

    categories: List[Dict[str, Any]] = []
    for row in prelim:
        b_i = row["weight"] * B_now
        u_i = row["usable_ckpt"]
        banked_i = max(0.0, u_i - b_i)
        t_i = row["target"]
        b_frac = min(1.0, max(0.0, b_i / t_i)) if t_i > 0.0 else 0.0
        u_frac = min(1.0, max(0.0, u_i / t_i)) if t_i > 0.0 else 0.0
        banked_frac = max(0.0, u_frac - b_frac)

        categories.append({
            **row,
            "balanced": b_i,
            "banked": banked_i,
            "balanced_frac": b_frac,
            "usable_frac": u_frac,
            "banked_frac": banked_frac,
            "is_bottleneck": row["key"] == bottleneck_key,
        })

    return {
        "total_target": T,
        "total_collected": total_collected,
        "raw_fill_pct": raw_fill_pct,
        "usable_ckpt_total": usable_ckpt_total,
        "ckpt_fill_pct": P_ckpt,
        "balanced_now": B_now,
        "balanced_pct": P_bal,
        "banked_total": max(0.0, usable_ckpt_total - B_now),
        "overflow_total": overflow_total,
        "bottleneck_key": bottleneck_key,
        "bottleneck_label": bottleneck["label"],
        "bottleneck_fill_pct": bottleneck["fill_pct"],
        "bottleneck_share_pct": bottleneck["weight"] * 100.0,
        "bottleneck_collected": bottleneck["collected"],
        "bottleneck_target": bottleneck["target"],
        "bottleneck_deficit": max(0.0, bottleneck["target"] - bottleneck["collected"]),
        "categories": categories,
    }


def compute_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of numeric/structural SVG payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_payload_sha256(svg_text: str) -> Optional[str]:
    """Extract embedded `payload_sha256` comment from an SVG string, if present."""
    m = _PAYLOAD_HASH_RE.search(svg_text or "")
    return m.group(1) if m else None


def write_svg_if_changed(path: Path, svg_text: str) -> bool:
    """Write SVG to `path` only when its numeric `payload_sha256` changed (skips timestamp-only churn)."""
    new_hash = extract_payload_sha256(svg_text)
    if path.is_file() and new_hash is not None:
        try:
            old_hash = extract_payload_sha256(path.read_text(encoding="utf-8"))
            if old_hash == new_hash:
                return False
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg_text, encoding="utf-8", newline="\n")
    return True


def _svg_defs(total_h: int) -> str:
    return (
        "  <defs>\n"
        f'    <clipPath id="card_clip"><rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0"/></clipPath>\n'
        '    <pattern id="hatch_banked" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">\n'
        '      <rect width="8" height="8" fill="#BAE6FD"/>\n'
        '      <line x1="0" y1="0" x2="0" y2="8" stroke="#0369A1" stroke-width="3.2"/>\n'
        "    </pattern>\n"
        "  </defs>"
    )


def _render_ladder_pills(
    els: List[str],
    steps: Sequence[Tuple[Any, ...]],
    *,
    right_x: float = 1124.0,
    y: float = 24.0,
) -> None:
    """Render right-aligned checkpoint ladder pills (`10B ✓ · 30B [Active] · 60B · 90B`).

    Each entry is `(label, active)` or `(label, active, completed)`.
    """
    pill_specs: List[Tuple[str, float, bool, bool]] = []
    for entry in steps:
        label = str(entry[0])
        active = bool(entry[1])
        done = bool(entry[2]) if len(entry) > 2 else False
        if active:
            txt = f"{label} [Active]"
        elif done:
            txt = f"{label} ✓"
        else:
            txt = label
        w = max(54.0, len(txt) * 7.2 + 20.0)
        pill_specs.append((txt, w, active, done))
    gap = 8.0
    total_w = sum(w for _, w, _, _ in pill_specs) + gap * max(0, len(pill_specs) - 1)
    cx = right_x - total_w
    for txt, w, active, done in pill_specs:
        if active:
            fill, stroke, tfill = _COLOR_GREEN, _COLOR_GREEN, "#FFFFFF"
        elif done:
            fill, stroke, tfill = _COLOR_GREEN_BG, _COLOR_GREEN_BORDER, _COLOR_GREEN
        else:
            fill, stroke, tfill = "#F9FAFB", "#D1D5DB", "#374151"
        els.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{w:.1f}" height="24.0" rx="12.0" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        els.append(
            f'<text x="{cx + w / 2.0:.1f}" y="{y + 16.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11" font-weight="600" fill="{tfill}" text-anchor="middle">{_esc(txt)}</text>'
        )
        cx += w + gap


def _render_kpi_strip(
    els: List[str],
    metrics: Dict[str, Any],
    *,
    y: float = 112.0,
    target_label: str = "",
    fourth_card_override: Optional[Tuple[str, str, str, str, str, str]] = None,
) -> None:
    """Render the 4-card KPI strip (`Collected`, `Balanced Mix Now`, `Checkpoint Fill`, `#1 Bottleneck`)."""
    T = metrics["total_target"]
    t_lbl = target_label or (f"{T:.0f}B" if T >= 10 else f"{T:.1f}B")
    target_reached = metrics["balanced_pct"] >= 99.999 and metrics["bottleneck_deficit"] <= 1e-6
    fourth_card = (
        fourth_card_override
        if fourth_card_override is not None
        else (
            (
                "Checkpoint Target Status",
                "Target Reached",
                f"{_fmt_b(metrics['overflow_total'], signed=True)} overflow banked for next",
                _COLOR_GREEN,
                _COLOR_GREEN_BG,
                _COLOR_GREEN_BORDER,
            )
            if target_reached
            else (
                "#1 Bottleneck — Contribute Here",
                metrics["bottleneck_label"],
                f"{_fmt_b(metrics['bottleneck_collected'])} / {_fmt_b(metrics['bottleneck_target'])} "
                f"({metrics['bottleneck_fill_pct']:.1f}% · {metrics['bottleneck_share_pct']:.0f}% share)",
                _COLOR_BOTTLENECK_TEXT,
                _COLOR_BOTTLENECK_BG,
                _COLOR_BOTTLENECK_BORDER,
            )
        )
    )
    cards = [
        (
            "Total Collected",
            f"{_fmt_b(metrics['total_collected'])} / {t_lbl}",
            f"{metrics['raw_fill_pct']:.1f}% raw target ratio",
            "#111827",
            "#F9FAFB",
            "#E5E7EB",
        ),
        (
            "Usable in Balanced Mix Now",
            f"{_fmt_b(metrics['balanced_now'])} ({metrics['balanced_pct']:.1f}%)",
            "Exact unskewed mix ready today",
            _COLOR_GREEN,
            _COLOR_GREEN_BG,
            _COLOR_GREEN_BORDER,
        ),
        (
            "Checkpoint Fill (Capped)",
            f"{_fmt_b(metrics['usable_ckpt_total'])} ({metrics['ckpt_fill_pct']:.1f}%)",
            f"{_fmt_b(metrics['banked_total'])} banked waiting on bottleneck",
            _COLOR_BANKED,
            _COLOR_BANKED_BG,
            _COLOR_BANKED_BORDER,
        ),
        fourth_card,
    ]
    cw, gap = 257.0, 20.0
    for i, (title, val, sub, fg, bg, bdr) in enumerate(cards):
        cx = 36.0 + i * (cw + gap)
        val_fs = "13" if len(val) > 25 else ("15.5" if len(val) > 20 else ("18" if len(val) > 15 else "20"))
        els.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{cw:.1f}" height="82.0" rx="11.0" fill="{bg}" stroke="{bdr}" stroke-width="1.2"/>')
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{y + 22.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11.5" font-weight="600" fill="#4B5563" text-anchor="start">{_esc(title)}</text>'
        )
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{y + 49.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="{val_fs}" font-weight="700" fill="{fg}" text-anchor="start">{_esc(val)}</text>'
        )
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{y + 70.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11" font-weight="400" fill="#50596C" text-anchor="start">{_esc(sub)}</text>'
        )


def _render_composition_rows(
    els: List[str],
    metrics: Dict[str, Any],
    *,
    start_y: float,
    row_h: float = 34.0,
    bar_x: float = 322.0,
    bar_w: float = 470.0,
) -> float:
    """Render multi-layer horizontal bars + vertical dashed `P_bal%` watermark line."""
    cats = metrics["categories"]
    p_bal = max(0.0, min(100.0, float(metrics["balanced_pct"])))
    wm_x = bar_x + (p_bal / 100.0) * bar_w

    # Column headers
    els.append(
        f'<text x="36.0" y="{start_y - 10.0:.1f}" font-family="{_FONT_SANS}" '
        f'font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">CATEGORY &amp; SHARE</text>'
    )
    els.append(
        f'<text x="{bar_x:.1f}" y="{start_y - 10.0:.1f}" font-family="{_FONT_SANS}" '
        f'font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">CHECKPOINT FILL (0–100% OF TARGET)</text>'
    )
    els.append(
        f'<text x="{bar_x + bar_w + 14.0:.1f}" y="{start_y - 10.0:.1f}" font-family="{_FONT_SANS}" '
        f'font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">COLLECTED / TARGET · STATUS</text>'
    )

    target_reached = metrics["balanced_pct"] >= 99.999 and metrics["bottleneck_deficit"] <= 1e-6
    for idx, cat in enumerate(cats):
        ry = start_y + idx * row_h
        is_bn = bool(cat["is_bottleneck"]) and not target_reached and cat["needed"] > 1e-6
        if idx % 2 == 0:
            els.append(f'<rect x="36.0" y="{ry:.1f}" width="1088.0" height="{row_h - 4.0:.1f}" rx="6.0" fill="#F9FAFB"/>')

        lbl_col = _COLOR_BOTTLENECK_TEXT if is_bn else "#111827"
        lbl_wt = "700" if is_bn else "600"
        els.append(
            f'<text x="44.0" y="{ry + 19.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="12" font-weight="{lbl_wt}" fill="{lbl_col}" text-anchor="start">{_esc(cat["label"])}</text>'
        )

        # Share pill
        share_pct = cat["weight"] * 100.0
        share_txt = f"{share_pct:.0f}%" if abs(share_pct - round(share_pct)) < 0.05 else f"{share_pct:.1f}%"
        els.append(f'<rect x="264.0" y="{ry + 5.0:.1f}" width="46.0" height="20.0" rx="10.0" fill="#EEF2F6" stroke="#D1D5DB" stroke-width="0.8"/>')
        els.append(
            f'<text x="287.0" y="{ry + 18.5:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="10.5" font-weight="600" fill="#374151" text-anchor="middle">{_esc(share_txt)}</text>'
        )

        # 4-segment bar (Track -> Hatched Banked -> Solid Balanced)
        bar_y = ry + 8.0
        bar_h = 14.0
        els.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4.0" fill="{_COLOR_TRACK}"/>')

        u_w = max(0.0, min(bar_w, cat["usable_frac"] * bar_w))
        if u_w > 0.5:
            els.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{u_w:.2f}" height="{bar_h:.1f}" rx="4.0" fill="url(#hatch_banked)"/>')

        b_w = max(0.0, min(bar_w, cat["balanced_frac"] * bar_w))
        if b_w > 0.5:
            els.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{b_w:.2f}" height="{bar_h:.1f}" rx="4.0" fill="{_COLOR_GREEN}"/>')

        # Right monospace readout
        readout = f"{_fmt_b(cat['collected'])} / {_fmt_b(cat['target'])} ({cat['fill_pct']:.1f}%)"
        els.append(
            f'<text x="{bar_x + bar_w + 14.0:.1f}" y="{ry + 19.0:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="11.5" font-weight="600" fill="#1F2937" text-anchor="start">{_esc(readout)}</text>'
        )

        # Status badge (Overflow pill or #1 Bottleneck badge)
        if cat["overflow"] > 0.005:
            ov_txt = f"{_fmt_b(cat['overflow'], signed=True)} Next"
            els.append(
                f'<rect x="1008.0" y="{ry + 5.0:.1f}" width="112.0" height="20.0" rx="10.0" '
                f'fill="{_COLOR_OVERFLOW_BG}" stroke="{_COLOR_OVERFLOW_BORDER}" stroke-width="1"/>'
            )
            els.append(
                f'<text x="1064.0" y="{ry + 18.5:.1f}" font-family="{_FONT_MONO}" '
                f'font-size="10.5" font-weight="700" fill="{_COLOR_OVERFLOW}" text-anchor="middle">{_esc(ov_txt)}</text>'
            )
        elif is_bn:
            els.append(
                f'<rect x="996.0" y="{ry + 5.0:.1f}" width="124.0" height="20.0" rx="10.0" '
                f'fill="{_COLOR_BOTTLENECK_BG}" stroke="{_COLOR_BOTTLENECK_BORDER}" stroke-width="1"/>'
            )
            els.append(
                f'<text x="1058.0" y="{ry + 18.5:.1f}" font-family="{_FONT_SANS}" '
                f'font-size="10.5" font-weight="700" fill="{_COLOR_BOTTLENECK_TEXT}" text-anchor="middle">&#9664; #1 Bottleneck</text>'
            )

    end_y = start_y + len(cats) * row_h
    # Single vertical dashed cdemy-Green watermark line cutting across every bar at P_bal%
    if p_bal <= 0.01:
        wm_line_x = bar_x - 2.0
        wm_anchor = "start"
        wm_tx = bar_x
    else:
        wm_line_x = wm_x
        wm_anchor = "start" if p_bal < 80.0 else "end"
        wm_tx = wm_x + 5.0 if p_bal < 80.0 else wm_x - 5.0
    els.append(
        f'<line x1="{wm_line_x:.2f}" y1="{start_y - 2.0:.1f}" x2="{wm_line_x:.2f}" y2="{end_y - 2.0:.1f}" '
        f'stroke="{_COLOR_GREEN}" stroke-width="1.8" stroke-dasharray="4,3"/>'
    )
    els.append(
        f'<text x="{wm_tx:.2f}" y="{end_y + 11.0:.1f}" font-family="{_FONT_MONO}" '
        f'font-size="10" font-weight="700" fill="{_COLOR_GREEN}" text-anchor="{wm_anchor}">'
        f'Balanced Watermark: {p_bal:.1f}%</text>'
    )
    return end_y + 20.0


def _render_footer_legend(els: List[str], *, y: float, cli_cta: str) -> None:
    els.append(f'<line x1="36.0" y1="{y:.1f}" x2="1124.0" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
    ly = y + 22.0
    swatches = [
        (36.0, _COLOR_GREEN, "Balanced Now"),
        (162.0, "url(#hatch_banked)", "Banked (Waiting on Bottleneck)"),
        (378.0, _COLOR_TRACK, "Still Needed"),
        (492.0, _COLOR_OVERFLOW, "+Overflow (Next Ckpt)"),
    ]
    for sx, sfill, slabel in swatches:
        stroke_attr = ' stroke="#0369A1" stroke-width="0.8"' if "hatch" in sfill else ""
        els.append(f'<rect x="{sx:.1f}" y="{ly - 10.0:.1f}" width="12.0" height="12.0" rx="3.0" fill="{sfill}"{stroke_attr}/>')
        els.append(
            f'<text x="{sx + 18.0:.1f}" y="{ly:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11" font-weight="500" fill="#374151" text-anchor="start">{_esc(slabel)}</text>'
        )

    cta_w = max(210.0, len(cli_cta) * 6.9 + 24.0)
    cta_x = 1124.0 - cta_w
    els.append(f'<rect x="{cta_x:.1f}" y="{ly - 14.5:.1f}" width="{cta_w:.1f}" height="22.0" rx="11.0" fill="{_COLOR_GREEN_BG}" stroke="{_COLOR_GREEN_BORDER}" stroke-width="1"/>')
    els.append(
        f'<text x="{cta_x + cta_w / 2.0:.1f}" y="{ly:.1f}" font-family="{_FONT_MONO}" '
        f'font-size="10.5" font-weight="700" fill="{_COLOR_GREEN}" text-anchor="middle">{_esc(cli_cta)}</text>'
    )


def render_nate_v3_svg(
    *,
    collected_by_pillar: Mapping[str, float],
    active_target_b: float = 5.0,
    updated_utc: str = "",
    shares: Sequence[Tuple[str, str, float]] = NATE_V3_RECOMMENDED_50B_SHARES,
    total_shards: int = 0,
    total_rows: int = 0,
    admitted_pools: int = 0,
) -> str:
    """Render `docs/assets/progress_nate_v3.svg` (10-pillar composition vs. active checkpoint)."""
    metrics = compute_composition_metrics(shares, collected_by_pillar, active_target_b)

    payload_for_hash = {
        "kind": "nate_v3",
        "render_v": 2,
        "active_target_b": round(float(active_target_b), 4),
        "total_shards": int(total_shards),
        "total_rows": int(total_rows),
        "admitted_pools": int(admitted_pools),
        "collected_by_pillar": {k: round(float(collected_by_pillar.get(k, 0.0) or 0.0), 6) for k, _, _ in shares},
    }
    payload_hash = compute_payload_sha256(payload_for_hash)

    ladder = [
        ("5B", abs(active_target_b - 5.0) < 0.1),
        ("50B", abs(active_target_b - 50.0) < 0.1),
        ("100B", abs(active_target_b - 100.0) < 0.1),
        ("250B", abs(active_target_b - 250.0) < 0.1),
    ]
    rows_y = 228.0
    row_h = 34.0
    after_bars_y = rows_y + len(metrics["categories"]) * row_h + 24.0
    footer_h = 46.0
    total_h = int(round(after_bars_y + footer_h))

    els: List[str] = [
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="#FFFFFF"/>',
        '<rect x="1.0" y="1.0" width="1158.0" height="7.0" fill="#06840D" clip-path="url(#card_clip)"/>',
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>',
        f'<text x="36.0" y="44.0" font-family="{_FONT_SANS}" font-size="22" font-weight="700" fill="#111827" text-anchor="start">arvedo/nate-base-v3 — 10-Pillar Composition Progress</text>',
        f'<text x="36.0" y="68.0" font-family="{_FONT_SANS}" font-size="13" font-weight="400" fill="#50596C" text-anchor="start">'
        f'{_esc(f"Unrestricted commercial open mixture · {total_shards} shards · {total_rows:,} rows · {admitted_pools or 83} registry pools")}</text>',
    ]
    _render_ladder_pills(els, ladder, right_x=1124.0, y=22.0)
    ts_lbl = f"Updated {updated_utc}" if updated_utc else "Live HF snapshot"
    els.append(
        f'<text x="1124.0" y="68.0" font-family="{_FONT_MONO}" font-size="10.5" font-weight="500" fill="#6B7280" text-anchor="end">{_esc(ts_lbl)}</text>'
    )
    els.append('<line x1="36.0" y1="88.0" x2="1124.0" y2="88.0" stroke="#E5E7EB" stroke-width="1"/>')

    t_lbl = f"{active_target_b:.0f}B Phase 1" if abs(active_target_b - 5.0) < 0.1 else f"{active_target_b:.0f}B"
    _render_kpi_strip(els, metrics, y=104.0, target_label=t_lbl)
    end_y = _render_composition_rows(els, metrics, start_y=rows_y, row_h=row_h)
    _render_footer_legend(els, y=end_y + 4.0, cli_cta="Run: nate-contribute --contributor-name YourName")

    body = "\n  ".join(els)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<!-- payload_sha256:{payload_hash} -->\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {total_h}" width="1160" height="{total_h}" role="img">\n'
        '  <title>arvedo/nate-base-v3 — Live 10-Pillar Composition Progress</title>\n'
        f"{_svg_defs(total_h)}\n"
        f"  {body}\n"
        "</svg>\n"
    )


def render_librememo_svg(
    *,
    specialist_b: float,
    nate_base_b: float,
    factory_b: float,
    enr_units_merged: int,
    enr_total_units: int,
    packed_b: float,
    trained_b: float,
    active_target_b: float = 10.0,
    updated_utc: str = "",
    macro_shares: Optional[Sequence[Tuple[str, str, float]]] = None,
) -> str:
    """Render `docs/assets/progress_librememo.svg` (Macro mix + sub-streams + packed/trained strip)."""
    eff_shares = macro_shares if macro_shares is not None else librememo_shares_for_target(active_target_b)
    collected_macro = {"specialist": float(specialist_b), "nate_base": float(nate_base_b)}
    metrics = compute_composition_metrics(eff_shares, collected_macro, active_target_b)

    payload_for_hash = {
        "kind": "librememo_v2",
        "render_v": 4,
        "active_target_b": round(float(active_target_b), 4),
        "specialist_b": round(float(specialist_b), 4),
        "nate_base_b": round(float(nate_base_b), 4),
        "factory_b": round(float(factory_b), 4),
        "enr_units_merged": int(enr_units_merged),
        "enr_total_units": int(enr_total_units),
        "packed_b": round(float(packed_b), 4),
        "trained_b": round(float(trained_b), 4),
    }
    payload_hash = compute_payload_sha256(payload_for_hash)

    def _milestone_done(m_b: float) -> bool:
        return (
            active_target_b > m_b + 0.1
            and float(packed_b) >= m_b - 1e-6
            and float(trained_b) >= m_b - 1e-6
        )

    ladder = [
        ("10B Preview", abs(active_target_b - 10.0) < 0.1, _milestone_done(10.0)),
        ("30B", abs(active_target_b - 30.0) < 0.1, _milestone_done(30.0)),
        ("60B", abs(active_target_b - 60.0) < 0.1, _milestone_done(60.0)),
        ("90B", abs(active_target_b - 90.0) < 0.1, _milestone_done(90.0)),
    ]
    macro_y = 228.0
    row_h = 34.0
    sub_y = macro_y + len(metrics["categories"]) * row_h + 36.0
    strip_y = sub_y + 78.0
    footer_y = strip_y + 88.0
    total_h = int(round(footer_y + 46.0))

    els: List[str] = [
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="#FFFFFF"/>',
        '<rect x="1.0" y="1.0" width="1158.0" height="7.0" fill="#06840D" clip-path="url(#card_clip)"/>',
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>',
        f'<text x="36.0" y="44.0" font-family="{_FONT_SANS}" font-size="20" font-weight="700" fill="#111827" text-anchor="start">LibreMemo V2 — Dataset Composition &amp; Pretraining Progress</text>',
        f'<text x="36.0" y="68.0" font-family="{_FONT_SANS}" font-size="13" font-weight="400" fill="#50596C" text-anchor="start">Needed vs. Collected vs. Ratio-Balanced Usable across Specialist &amp; Nate Base streams</text>',
    ]
    _render_ladder_pills(els, ladder, right_x=1124.0, y=22.0)
    ts_lbl = f"Updated {updated_utc}" if updated_utc else "Live HF snapshot"
    els.append(
        f'<text x="1124.0" y="68.0" font-family="{_FONT_MONO}" font-size="10.5" font-weight="500" fill="#6B7280" text-anchor="end">{_esc(ts_lbl)}</text>'
    )
    els.append('<line x1="36.0" y1="88.0" x2="1124.0" y2="88.0" stroke="#E5E7EB" stroke-width="1"/>')

    t_lbl = "10B Preview" if abs(active_target_b - 10.0) < 0.1 else f"{active_target_b:.0f}B"
    fourth_card_override: Optional[Tuple[str, str, str, str, str, str]] = None
    if metrics["balanced_pct"] >= 99.999 and metrics["bottleneck_deficit"] <= 1e-6:
        if float(packed_b) < active_target_b - 1e-6:
            fourth_card_override = (
                "Packing & Training Gate",
                f"{int(round(packed_b))} / {int(round(active_target_b))} Batches",
                f"{trained_b:.2f}B / {active_target_b:.0f}B trained · est. data ready",
                _COLOR_AMBER,
                "#FFFBEB",
                "#FDE68A",
            )
        elif float(trained_b) < active_target_b - 1e-6:
            fourth_card_override = (
                "Training In Progress",
                f"{trained_b:.2f}B / {active_target_b:.0f}B Trained",
                f"{int(round(packed_b))} / {int(round(active_target_b))} batches packed ({100.0 * trained_b / active_target_b:.1f}%)",
                _COLOR_BANKED,
                _COLOR_BANKED_BG,
                _COLOR_BANKED_BORDER,
            )
    _render_kpi_strip(els, metrics, y=104.0, target_label=t_lbl, fourth_card_override=fourth_card_override)
    _render_composition_rows(els, metrics, start_y=macro_y, row_h=row_h)

    # Sub-streams section
    els.append(
        f'<text x="36.0" y="{sub_y:.1f}" font-family="{_FONT_SANS}" '
        f'font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">SUB-STREAMS</text>'
    )
    spec_target_b = next((c["target"] for c in metrics["categories"] if c["key"] == "specialist"), 6.16)
    enr_denom = max(1, enr_total_units) if enr_total_units > 0 else 120
    enr_pct = min(100.0, 100.0 * enr_units_merged / enr_denom)
    fac_pct = min(100.0, 100.0 * factory_b / max(1e-6, spec_target_b))
    sub_cards = [
        (
            "Synthetic Factory (Teacher)",
            f"{factory_b:.2f}B est. tok ({fac_pct:.1f}% of {spec_target_b:.2f}B)",
            fac_pct / 100.0,
            _COLOR_GREEN,
            "",
        ),
        (
            "Wave-8B Blind-Chat Enrichment",
            f"{enr_units_merged:,} / {enr_total_units or 120:,} units ({enr_pct:.1f}%)",
            enr_pct / 100.0,
            _COLOR_AMBER if enr_pct < 10.0 else _COLOR_BANKED,
            "#1 Sub-Stream Bottleneck" if enr_pct < 50.0 else "",
        ),
    ]
    sw, sgap = 534.0, 20.0
    for i, (stitle, sval, sfrac, scol, badge) in enumerate(sub_cards):
        sx = 36.0 + i * (sw + sgap)
        els.append(f'<rect x="{sx:.1f}" y="{sub_y + 10.0:.1f}" width="{sw:.1f}" height="52.0" rx="10.0" fill="#F9FAFB" stroke="#E5E7EB" stroke-width="1"/>')
        els.append(
            f'<text x="{sx + 14.0:.1f}" y="{sub_y + 29.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11.5" font-weight="600" fill="#111827" text-anchor="start">{_esc(stitle)}</text>'
        )
        els.append(
            f'<text x="{sx + sw - 14.0:.1f}" y="{sub_y + 29.0:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="11" font-weight="600" fill="#374151" text-anchor="end">{_esc(sval)}</text>'
        )
        els.append(f'<rect x="{sx + 14.0:.1f}" y="{sub_y + 40.0:.1f}" width="{sw - 28.0:.1f}" height="10.0" rx="5.0" fill="{_COLOR_TRACK}"/>')
        fw = max(6.0 if sfrac > 0 else 0.0, min(1.0, sfrac) * (sw - 28.0))
        if fw > 0.0:
            els.append(f'<rect x="{sx + 14.0:.1f}" y="{sub_y + 40.0:.1f}" width="{fw:.1f}" height="10.0" rx="5.0" fill="{scol}"/>')
        if badge:
            els.append(
                f'<rect x="{sx + 220.0:.1f}" y="{sub_y + 16.0:.1f}" width="138.0" height="17.0" rx="8.5" '
                f'fill="{_COLOR_BOTTLENECK_BG}" stroke="{_COLOR_BOTTLENECK_BORDER}" stroke-width="0.8"/>'
            )
            els.append(
                f'<text x="{sx + 289.0:.1f}" y="{sub_y + 28.0:.1f}" font-family="{_FONT_SANS}" '
                f'font-size="9.5" font-weight="700" fill="{_COLOR_BOTTLENECK_TEXT}" text-anchor="middle">{_esc(badge)}</text>'
            )

    # Packed & Trained Progress Strip (track immediate 10B preview release until trained >= 10B)
    train_target_b = 10.0 if trained_b < 10.0 else active_target_b
    packed_pct = min(100.0, max(0.0, 100.0 * packed_b / max(1e-6, train_target_b)))
    trained_pct = min(100.0, max(0.0, 100.0 * trained_b / max(1e-6, train_target_b)))
    packed_sub = (
        f"{100.0 * packed_b / active_target_b:.1f}% of {active_target_b:.0f}B target · 1B real tokens per verified rolling batch"
        if active_target_b > train_target_b + 0.1
        else "1B real tokens per verified rolling batch"
    )
    trained_sub = (
        f"{100.0 * trained_b / active_target_b:.1f}% of {active_target_b:.0f}B target · Roadmap: 30B -> exp. post-training -> 60B / 90B"
        if active_target_b > train_target_b + 0.1
        else "Roadmap: 30B -> small exp. post-training -> 60B / 90B"
    )
    strip_cards = [
        (
            "Packed Batches Ready",
            f"{packed_b:.2f}B / {train_target_b:.1f}B ({packed_pct:.1f}%)",
            packed_sub,
            packed_pct / 100.0,
            "#0F766E",
        ),
        (
            "Pretraining (1.8B)",
            f"{trained_b:.2f}B / {train_target_b:.1f}B ({trained_pct:.1f}%)",
            trained_sub,
            trained_pct / 100.0,
            _COLOR_GREEN,
        ),
    ]
    for i, (ptitle, pval, psub, pfrac, pcol) in enumerate(strip_cards):
        px = 36.0 + i * (sw + sgap)
        els.append(f'<rect x="{px:.1f}" y="{strip_y:.1f}" width="{sw:.1f}" height="70.0" rx="10.0" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="1"/>')
        els.append(
            f'<text x="{px + 14.0:.1f}" y="{strip_y + 20.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="12" font-weight="600" fill="#111827" text-anchor="start">{_esc(ptitle)}</text>'
        )
        els.append(
            f'<text x="{px + sw - 14.0:.1f}" y="{strip_y + 20.0:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="11" font-weight="600" fill="{pcol}" text-anchor="end">{_esc(pval)}</text>'
        )
        els.append(f'<rect x="{px + 14.0:.1f}" y="{strip_y + 31.0:.1f}" width="{sw - 28.0:.1f}" height="11.0" rx="5.5" fill="{_COLOR_TRACK}"/>')
        fw = max(6.0 if pfrac > 0 else 0.0, min(1.0, pfrac) * (sw - 28.0))
        if fw > 0.0:
            els.append(f'<rect x="{px + 14.0:.1f}" y="{strip_y + 31.0:.1f}" width="{fw:.1f}" height="11.0" rx="5.5" fill="{pcol}"/>')
        els.append(
            f'<text x="{px + 14.0:.1f}" y="{strip_y + 58.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="10.5" font-weight="400" fill="#50596C" text-anchor="start">{_esc(psub)}</text>'
        )

    _render_footer_legend(els, y=footer_y, cli_cta="Run: librememo-contribute | librememo-enrich")

    body = "\n  ".join(els)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<!-- payload_sha256:{payload_hash} -->\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {total_h}" width="1160" height="{total_h}" role="img">\n'
        '  <title>LibreMemo V2 — Composition &amp; Pretraining Progress</title>\n'
        f"{_svg_defs(total_h)}\n"
        f"  {body}\n"
        "</svg>\n"
    )


def render_synth_factory_svg(
    *,
    std_done: int,
    std_total: int,
    long_done: int,
    long_total: int,
    ultra_done: int,
    ultra_total: int,
    enr_done: int,
    enr_total: int,
    factory_b: float,
    factory_rows: int,
    n_contributors: int,
    enr_rows_accepted: int = 0,
    enr_unit_rows: int = 0,
    updated_utc: str = "",
) -> str:
    """Render `docs/assets/progress_synth_factory.svg` (work-queue completion across tiers + Wave-8B)."""
    merged_pkgs = max(0, int(std_done)) + max(0, int(long_done)) + max(0, int(ultra_done))
    total_pkgs = max(0, int(std_total)) + max(0, int(long_total)) + max(0, int(ultra_total))
    open_std = max(0, int(std_total) - int(std_done))
    open_long = max(0, int(long_total) - int(long_done))
    open_ultra = max(0, int(ultra_total) - int(ultra_done))
    open_pkgs = open_std + open_long + open_ultra
    overall_pct = (100.0 * merged_pkgs / total_pkgs) if total_pkgs > 0 else 0.0
    enr_pct = (100.0 * enr_done / enr_total) if enr_total > 0 else 0.0

    rows_spec = [
        ("std", "Standard Teacher (<= 8k ctx)", "16-24 GB+", max(0, int(std_done)), max(0, int(std_total)), _COLOR_GREEN, "pkgs"),
        ("long", "LongCtx Teacher (8k-32k ctx)", "40 GB+", max(0, int(long_done)), max(0, int(long_total)), _COLOR_BANKED, "pkgs"),
        ("ultra", "Ultra-LongCtx (32k-110k ctx)", "80 GB+ / 131k", max(0, int(ultra_done)), max(0, int(ultra_total)), _COLOR_AMBER, "pkgs"),
        ("enr", "Wave-8B Blind Enrichment", "Qwen4 / API", max(0, int(enr_done)), max(0, int(enr_total)), _COLOR_AMBER, "units"),
    ]
    active_rows = [r for r in rows_spec if r[4] > 0] or rows_spec
    bn_row = min(active_rows, key=lambda r: ((r[3] / r[4]) if r[4] > 0 else 1.0, r[0]))
    bn_pct = (100.0 * bn_row[3] / bn_row[4]) if bn_row[4] > 0 else 0.0

    payload_for_hash = {
        "kind": "synth_factory",
        "render_v": 2,
        "std_done": int(std_done),
        "std_total": int(std_total),
        "long_done": int(long_done),
        "long_total": int(long_total),
        "ultra_done": int(ultra_done),
        "ultra_total": int(ultra_total),
        "enr_done": int(enr_done),
        "enr_total": int(enr_total),
        "factory_b": round(float(factory_b), 4),
        "factory_rows": int(factory_rows),
        "n_contributors": int(n_contributors),
        "enr_rows_accepted": int(enr_rows_accepted),
        "enr_unit_rows": int(enr_unit_rows),
    }
    payload_hash = compute_payload_sha256(payload_for_hash)

    ladder = [
        ("Teacher Queue", True),
        ("Wave-8B", False),
        ("10B", False),
        ("30B", False),
    ]
    rows_y = 228.0
    row_h = 38.0
    bar_x = 342.0
    bar_w = 430.0
    after_bars_y = rows_y + len(rows_spec) * row_h + 18.0
    total_h = int(round(after_bars_y + 46.0))

    contrib_lbl = "1 contributor" if int(n_contributors) == 1 else f"{int(n_contributors)} contributors"
    els: List[str] = [
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="#FFFFFF"/>',
        '<rect x="1.0" y="1.0" width="1158.0" height="7.0" fill="#06840D" clip-path="url(#card_clip)"/>',
        f'<rect x="1.0" y="1.0" width="1158.0" height="{total_h - 2:.1f}" rx="16.0" fill="none" stroke="#E5E7EB" stroke-width="1.5"/>',
        f'<text x="36.0" y="44.0" font-family="{_FONT_SANS}" font-size="20" font-weight="700" fill="#111827" text-anchor="start">arvedo/librememo-v2-synth-factory — Work Queue</text>',
        f'<text x="36.0" y="68.0" font-family="{_FONT_SANS}" font-size="13" font-weight="400" fill="#50596C" text-anchor="start">'
        f'{_esc(f"Distributed Teacher & Wave-8B queue · {merged_pkgs:,} / {total_pkgs:,} pkgs · {int(factory_rows):,} rows · {contrib_lbl}")}</text>',
    ]
    _render_ladder_pills(els, ladder, right_x=1124.0, y=22.0)
    ts_lbl = f"Updated {updated_utc}" if updated_utc else "Live HF snapshot"
    els.append(
        f'<text x="1124.0" y="68.0" font-family="{_FONT_MONO}" font-size="10.5" font-weight="500" fill="#6B7280" text-anchor="end">{_esc(ts_lbl)}</text>'
    )
    els.append('<line x1="36.0" y1="88.0" x2="1124.0" y2="88.0" stroke="#E5E7EB" stroke-width="1"/>')

    cards = [
        (
            "Teacher Merged (pkg >= 1000)",
            f"{float(factory_b):.2f}B est. tok",
            f"{merged_pkgs:,} / {total_pkgs:,} pkgs ({overall_pct:.1f}%)",
            "#111827",
            "#F9FAFB",
            "#E5E7EB",
        ),
        (
            "Open Teacher Queue",
            f"{open_pkgs:,} pkgs",
            f"{open_std:,} std · {open_long:,} long · {open_ultra:,} ultra",
            _COLOR_GREEN,
            _COLOR_GREEN_BG,
            _COLOR_GREEN_BORDER,
        ),
        (
            "Wave-8B Enrichment",
            f"{int(enr_done):,} / {int(enr_total):,} units",
            f"{enr_pct:.1f}% ({int(enr_rows_accepted):,} / {int(enr_unit_rows):,} rows)",
            _COLOR_BANKED,
            _COLOR_BANKED_BG,
            _COLOR_BANKED_BORDER,
        ),
        (
            "#1 Bottleneck — Contribute Here",
            bn_row[1],
            f"{bn_row[3]:,} / {bn_row[4]:,} {bn_row[6]} ({bn_pct:.1f}%)",
            _COLOR_BOTTLENECK_TEXT,
            _COLOR_BOTTLENECK_BG,
            _COLOR_BOTTLENECK_BORDER,
        ),
    ]
    cw, gap, cy = 257.0, 20.0, 104.0
    for i, (title, val, sub, fg, bg, bdr) in enumerate(cards):
        cx = 36.0 + i * (cw + gap)
        val_fs = "13" if len(val) > 25 else ("15.5" if len(val) > 20 else ("18" if len(val) > 15 else "20"))
        els.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="82.0" rx="11.0" fill="{bg}" stroke="{bdr}" stroke-width="1.2"/>')
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{cy + 22.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11.5" font-weight="600" fill="#4B5563" text-anchor="start">{_esc(title)}</text>'
        )
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{cy + 49.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="{val_fs}" font-weight="700" fill="{fg}" text-anchor="start">{_esc(val)}</text>'
        )
        els.append(
            f'<text x="{cx + 14.0:.1f}" y="{cy + 70.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11" font-weight="400" fill="#50596C" text-anchor="start">{_esc(sub)}</text>'
        )

    els.extend([
        f'<text x="36.0" y="{rows_y - 10.0:.1f}" font-family="{_FONT_SANS}" font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">WORKSTREAM &amp; HARDWARE FIT</text>',
        f'<text x="{bar_x:.1f}" y="{rows_y - 10.0:.1f}" font-family="{_FONT_SANS}" font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">QUEUE COMPLETION (0–100%)</text>',
        f'<text x="{bar_x + bar_w + 14.0:.1f}" y="{rows_y - 10.0:.1f}" font-family="{_FONT_SANS}" font-size="11" font-weight="700" fill="#6B7280" text-anchor="start">MERGED / TOTAL · STATUS</text>',
    ])

    for idx, (rk, rlabel, hw_tag, rdone, rtotal, rcol, runit) in enumerate(rows_spec):
        ry = rows_y + idx * row_h
        is_bn = rk == bn_row[0]
        if idx % 2 == 0:
            els.append(f'<rect x="36.0" y="{ry:.1f}" width="1088.0" height="{row_h - 4.0:.1f}" rx="6.0" fill="#F9FAFB"/>')

        lbl_col = _COLOR_BOTTLENECK_TEXT if is_bn else "#111827"
        lbl_wt = "700" if is_bn else "600"
        els.append(
            f'<text x="44.0" y="{ry + 21.0:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11.5" font-weight="{lbl_wt}" fill="{lbl_col}" text-anchor="start">{_esc(rlabel)}</text>'
        )
        els.append(f'<rect x="242.0" y="{ry + 7.0:.1f}" width="90.0" height="20.0" rx="10.0" fill="#EEF2F6" stroke="#D1D5DB" stroke-width="0.8"/>')
        els.append(
            f'<text x="287.0" y="{ry + 20.5:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="10" font-weight="600" fill="#374151" text-anchor="middle">{_esc(hw_tag)}</text>'
        )

        frac = min(1.0, max(0.0, rdone / rtotal)) if rtotal > 0 else 0.0
        pct = (100.0 * rdone / rtotal) if rtotal > 0 else 0.0
        bar_y = ry + 10.0
        bar_h = 14.0
        els.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4.0" fill="{_COLOR_TRACK}"/>')
        fw = max(6.0 if frac > 0 else 0.0, frac * bar_w)
        if fw > 0.0:
            els.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{fw:.2f}" height="{bar_h:.1f}" rx="4.0" fill="{rcol}"/>')

        readout = f"{rdone:,} / {rtotal:,} {runit} ({pct:.1f}%)"
        els.append(
            f'<text x="{bar_x + bar_w + 14.0:.1f}" y="{ry + 21.0:.1f}" font-family="{_FONT_MONO}" '
            f'font-size="11" font-weight="600" fill="#1F2937" text-anchor="start">{_esc(readout)}</text>'
        )
        if is_bn:
            els.append(
                f'<rect x="996.0" y="{ry + 7.0:.1f}" width="124.0" height="20.0" rx="10.0" '
                f'fill="{_COLOR_BOTTLENECK_BG}" stroke="{_COLOR_BOTTLENECK_BORDER}" stroke-width="1"/>'
            )
            els.append(
                f'<text x="1058.0" y="{ry + 20.5:.1f}" font-family="{_FONT_SANS}" '
                f'font-size="10.5" font-weight="700" fill="{_COLOR_BOTTLENECK_TEXT}" text-anchor="middle">&#9664; #1 Bottleneck</text>'
            )

    els.append(f'<line x1="36.0" y1="{after_bars_y:.1f}" x2="1124.0" y2="{after_bars_y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
    ly = after_bars_y + 22.0
    swatches = [
        (36.0, _COLOR_GREEN, "Standard (<= 8k)"),
        (182.0, _COLOR_BANKED, "LongCtx (8k-32k)"),
        (334.0, _COLOR_AMBER, "Ultra-LongCtx / Wave-8B"),
        (530.0, _COLOR_TRACK, "Open Queue"),
    ]
    for sx, sfill, slabel in swatches:
        els.append(f'<rect x="{sx:.1f}" y="{ly - 10.0:.1f}" width="12.0" height="12.0" rx="3.0" fill="{sfill}"/>')
        els.append(
            f'<text x="{sx + 18.0:.1f}" y="{ly:.1f}" font-family="{_FONT_SANS}" '
            f'font-size="11" font-weight="500" fill="#374151" text-anchor="start">{_esc(slabel)}</text>'
        )
    cli_cta = "Run: librememo-contribute | librememo-enrich"
    cta_w = max(210.0, len(cli_cta) * 6.9 + 24.0)
    cta_x = 1124.0 - cta_w
    els.append(f'<rect x="{cta_x:.1f}" y="{ly - 14.5:.1f}" width="{cta_w:.1f}" height="22.0" rx="11.0" fill="{_COLOR_GREEN_BG}" stroke="{_COLOR_GREEN_BORDER}" stroke-width="1"/>')
    els.append(
        f'<text x="{cta_x + cta_w / 2.0:.1f}" y="{ly:.1f}" font-family="{_FONT_MONO}" '
        f'font-size="10.5" font-weight="700" fill="{_COLOR_GREEN}" text-anchor="middle">{_esc(cli_cta)}</text>'
    )

    body = "\n  ".join(els)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<!-- payload_sha256:{payload_hash} -->\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {total_h}" width="1160" height="{total_h}" role="img">\n'
        '  <title>arvedo/librememo-v2-synth-factory — Live Work-Queue Progress</title>\n'
        f"{_svg_defs(total_h)}\n"
        f"  {body}\n"
        "</svg>\n"
    )
