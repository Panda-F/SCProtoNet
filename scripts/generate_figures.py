#!/usr/bin/env python3
"""
Generate publication-grade vector figures (SVG, PDF, 300-DPI PNG) for SCProtoNet:
  1. assets/architecture.{svg,pdf,png}        — Overall SCProtoNet architecture (Fig. 1)
  2. assets/scrpg_module.{svg,pdf,png}        — SCRPG module (SRU + CRU + DySample) (Fig. 2)
  3. assets/efficiency_tradeoff.{svg,pdf,png} — COCO Speed vs. Accuracy trade-off (Fig. 3)

Requires only Python standard library for SVG generation, plus `rsvg-convert` (librsvg)
for vector PDF and crisp raster PNG export.
"""

import math
from pathlib import Path
import shutil
import subprocess


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def render_svg(svg_path: Path, scale: float = 3.0) -> None:
    """Export SVG to vector PDF and high-resolution PNG using rsvg-convert."""
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        print(f"[warn] rsvg-convert not found; skipping PDF/PNG export for {svg_path.name}")
        return
    pdf_path = svg_path.with_suffix(".pdf")
    png_path = svg_path.with_suffix(".png")
    subprocess.run([rsvg, "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(
        [rsvg, "-z", str(scale), "-b", "#ffffff", "-f", "png", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    print(f"[ok] Rendered {svg_path.name} -> {pdf_path.name}, {png_path.name}")


def iso_slab(
    cx: float,
    cy: float,
    w: float,
    h: float,
    depth: float,
    fill_top: str,
    fill_side: str,
    stroke: str,
    stroke_w: float = 1.35,
    skew: float = 13.0,
) -> str:
    """Draw a clean pseudo-3D isometric feature-map slab centered around (cx, cy)."""
    x0 = cx - w / 2
    x1 = cx + w / 2
    y0 = cy - h / 2
    y1 = cy + h / 2
    top_pts = (
        f"{x0 + skew:.1f},{y0:.1f} "
        f"{x1 + skew:.1f},{y0:.1f} "
        f"{x1 - skew:.1f},{y1:.1f} "
        f"{x0 - skew:.1f},{y1:.1f}"
    )
    front_pts = (
        f"{x0 - skew:.1f},{y1:.1f} "
        f"{x1 - skew:.1f},{y1:.1f} "
        f"{x1 - skew:.1f},{y1 + depth:.1f} "
        f"{x0 - skew:.1f},{y1 + depth:.1f}"
    )
    right_pts = (
        f"{x1 - skew:.1f},{y1:.1f} "
        f"{x1 + skew:.1f},{y0:.1f} "
        f"{x1 + skew:.1f},{y0 + depth:.1f} "
        f"{x1 - skew:.1f},{y1 + depth:.1f}"
    )
    return (
        f'<polygon points="{front_pts}" fill="{fill_side}" stroke="{stroke}" stroke-width="{stroke_w}" stroke-linejoin="round"/>\n'
        f'<polygon points="{right_pts}" fill="{fill_side}" fill-opacity="0.82" stroke="{stroke}" stroke-width="{stroke_w}" stroke-linejoin="round"/>\n'
        f'<polygon points="{top_pts}" fill="{fill_top}" stroke="{stroke}" stroke-width="{stroke_w}" stroke-linejoin="round"/>'
    )


def build_architecture_svg() -> str:
    """Figure 1: SCProtoNet Overall Architecture (CVPR/ICCV publication quality)."""
    W, H = 1380, 650

    y_p6 = 104
    y_p5 = 176
    y_p4 = 250
    y_p3 = 326
    y_p2 = 404

    x_swin = 180
    x_p = 468
    x_n = 735

    parts = []
    parts.append(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .title {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 700; fill: #0F172A; }}
      .label {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #1E293B; }}
      .sub {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #475569; }}
      .tag {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #334155; }}
      .math {{ font-family: "STIX Two Math", "STIX Two Text", Georgia, serif; font-style: italic; fill: #1E293B; }}
      .math-rm {{ font-family: "STIX Two Text", Georgia, serif; font-style: normal; }}
      .mono {{ font-family: "Menlo", "SF Mono", monospace; fill: #334155; }}
    </style>

    <filter id="cardShadow" x="-8%" y="-8%" width="116%" height="120%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>

    <marker id="arrowSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#2563EB"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#EA580C"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#059669"/>
    </marker>
    <marker id="arrowPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#7C3AED"/>
    </marker>

    <linearGradient id="protoGrad1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0EA5E9"/>
      <stop offset="50%" stop-color="#10B981"/>
      <stop offset="100%" stop-color="#1E3A8A"/>
    </linearGradient>
    <linearGradient id="protoGrad2" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#1D4ED8"/>
      <stop offset="55%" stop-color="#06B6D4"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="protoGrad3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="60%" stop-color="#14B8A6"/>
      <stop offset="100%" stop-color="#1E40AF"/>
    </linearGradient>
    <linearGradient id="sceneBg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#E2E8F0"/>
      <stop offset="52%" stop-color="#CBD5E1"/>
      <stop offset="53%" stop-color="#DCFCE7"/>
      <stop offset="100%" stop-color="#BBF7D0"/>
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ===================== STAGE CONTAINERS ===================== -->
  <!-- 1. Swin Transformer Tiny Backbone -->
  <rect x="26" y="22" width="302" height="546" rx="14" fill="#F8FAFC" stroke="#93C5FD" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="46" y="36" width="262" height="28" rx="7" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1"/>
  <text x="177" y="55" text-anchor="middle" font-size="13.5" class="title" fill="#1E40AF">Swin Transformer Tiny Backbone</text>

  <!-- 2. Sim-BFF Container -->
  <rect x="348" y="22" width="498" height="428" rx="14" fill="#FFFBEB" fill-opacity="0.55" stroke="#FCD34D" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="382" y="36" width="430" height="28" rx="7" fill="#FEF3C7" stroke="#FDE68A" stroke-width="1"/>
  <text x="597" y="55" text-anchor="middle" font-size="13.5" class="title" fill="#92400E">Simplified Bi-directional Feature Fusion (Sim-BFF)</text>

  <text x="{x_p}" y="80" text-anchor="middle" font-size="11.3" class="tag" fill="#B45309">Top-Down Path (P₆ → P₂)</text>
  <text x="{x_n}" y="80" text-anchor="middle" font-size="11.3" class="tag" fill="#C2410C">Bottom-Up Adaptive Path (N₂ → N₆)</text>

  <!-- 3. SCRPG Container -->
  <rect x="348" y="464" width="498" height="104" rx="14" fill="#ECFDF5" fill-opacity="0.72" stroke="#6EE7B7" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="454" y="472" width="376" height="20" rx="5" fill="#D1FAE5" fill-opacity="0.85"/>
  <text x="642" y="486" text-anchor="middle" font-size="11.3" class="title" fill="#065F46">SCRPG · Spatial &amp; Channel Reconstruction Prototype Generation</text>

  <!-- 4. Detection & Mask Assembly Container -->
  <rect x="870" y="22" width="484" height="546" rx="14" fill="#FAF5FF" fill-opacity="0.55" stroke="#C4B5FD" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="916" y="36" width="392" height="28" rx="7" fill="#EDE9FE" stroke="#DDD6FE" stroke-width="1"/>
  <text x="1112" y="55" text-anchor="middle" font-size="13.5" class="title" fill="#5B21B6">Prediction Head &amp; Prototype Mask Assembly</text>
''')

    # ===================== 1. INPUT IMAGE & LINEAR EMBEDDING =====================
    parts.append(f'''
  <g transform="translate(93, 490)" filter="url(#cardShadow)">
    <rect x="0" y="0" width="174" height="56" rx="7" fill="url(#sceneBg)" stroke="#334155" stroke-width="1.5"/>
    <circle cx="42" cy="21" r="6" fill="#475569"/>
    <rect x="35" y="28" width="14" height="18" rx="4" fill="#64748B"/>
    <circle cx="88" cy="19" r="7" fill="#334155"/>
    <rect x="79" y="27" width="18" height="21" rx="5" fill="#475569"/>
    <circle cx="132" cy="23" r="5.5" fill="#475569"/>
    <rect x="125" y="29" width="14" height="17" rx="4" fill="#64748B"/>
    <g stroke="#FFFFFF" stroke-opacity="0.65" stroke-width="0.9">
      <line x1="29" y1="0" x2="29" y2="56"/><line x1="58" y1="0" x2="58" y2="56"/>
      <line x1="87" y1="0" x2="87" y2="56"/><line x1="116" y1="0" x2="116" y2="56"/>
      <line x1="145" y1="0" x2="145" y2="56"/>
      <line x1="0" y1="18.7" x2="174" y2="18.7"/><line x1="0" y1="37.3" x2="174" y2="37.3"/>
    </g>
  </g>
  <text x="{x_swin}" y="560" text-anchor="middle" font-size="10.8" class="sub">Input Image (H × W × 3) + 4×4 Patch Partition</text>

  <rect x="108" y="448" width="144" height="22" rx="5" fill="#1D4ED8" stroke="#1E3A8A" stroke-width="1.2"/>
  <text x="{x_swin}" y="463" text-anchor="middle" font-size="11" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">Linear Embedding (C=96)</text>
  <line x1="{x_swin}" y1="490" x2="{x_swin}" y2="473" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
  <line x1="{x_swin}" y1="448" x2="{x_swin}" y2="424" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arrowBlue)"/>
''')

    # ===================== Swin-Tiny 4 Hierarchical Stages =====================
    swin_stages = [
        (y_p2, 138, 20, 7, "Stage 1 (×2)", "H/4, 96"),
        (y_p3, 120, 18, 7, "Stage 2 (×2)", "H/8, 192"),
        (y_p4, 102, 16, 7, "Stage 3 (×6)", "H/16, 384"),
        (y_p5, 86, 15, 7, "Stage 4 (×2)", "H/32, 768"),
    ]
    for idx, (yc, sw, sh, dp, stg, dims) in enumerate(swin_stages):
        parts.append(iso_slab(x_swin, yc, sw, sh, dp, "#DBEAFE", "#93C5FD", "#2563EB", 1.35, 11))
        parts.append(
            f'<text x="{x_swin}" y="{yc + 3.8:.1f}" text-anchor="middle" font-size="10.8" class="label" fill="#1E3A8A">{stg}</text>'
        )
        parts.append(
            f'<text x="{x_swin - sw/2 - 15:.1f}" y="{yc + 3.8:.1f}" text-anchor="end" font-size="9.8" class="mono">{dims}</text>'
        )
        if idx < 3:
            y_next = swin_stages[idx + 1][0]
            parts.append(
                f'<line x1="{x_swin}" y1="{yc - sh/2 - 2:.1f}" x2="{x_swin}" y2="{y_next + swin_stages[idx+1][2]/2 + dp + 4:.1f}" '
                f'stroke="#2563EB" stroke-width="1.7" marker-end="url(#arrowBlue)"/>'
            )
            parts.append(
                f'<text x="{x_swin + 8}" y="{(yc + y_next)/2 + 3:.1f}" font-size="9.2" class="sub" fill="#3B82F6">Patch Merge</text>'
            )

    # ===================== 2. Sim-BFF TOP-DOWN & BOTTOM-UP =====================
    p_levels = [
        (y_p6, 56, 13, 6, "P6"),
        (y_p5, 74, 14, 6, "P5"),
        (y_p4, 92, 16, 6, "P4"),
        (y_p3, 110, 18, 6, "P3"),
        (y_p2, 130, 20, 6, "P2"),
    ]
    n_levels = [
        (y_p6, 56, 13, 6, "N6"),
        (y_p5, 74, 14, 6, "N5"),
        (y_p4, 92, 16, 6, "N4"),
        (y_p3, 110, 18, 6, "N3"),
        (y_p2, 130, 20, 6, "N2"),
    ]

    for idx, (yc, sw, _, _, _, _) in enumerate(swin_stages):
        p_w = p_levels[4 - idx][1]
        x_start = x_swin + sw / 2 + 15
        x_end = x_p - p_w / 2 - 17
        parts.append(
            f'<line x1="{x_start:.1f}" y1="{yc}" x2="{x_end:.1f}" y2="{yc}" '
            f'stroke="#64748B" stroke-width="1.6" marker-end="url(#arrowSlate)"/>'
        )
        parts.append(
            f'<text x="{(x_start + x_end)/2:.1f}" y="{yc - 6}" text-anchor="middle" font-size="9.5" class="sub">1×1 Conv</text>'
        )

    for yc, pw, ph, dp, pname in p_levels:
        parts.append(iso_slab(x_p, yc, pw, ph, dp, "#FEF3C7", "#FCD34D", "#D97706", 1.35, 11))
        parts.append(f'<text x="{x_p}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="title" fill="#92400E">{pname}</text>')

    # P5 -> P6 (downsample)
    parts.append(
        f'<line x1="{x_p}" y1="{y_p5 - 9}" x2="{x_p}" y2="{y_p6 + 16}" '
        f'stroke="#D97706" stroke-width="1.6" stroke-dasharray="3,2" marker-end="url(#arrowAmber)"/>'
    )
    parts.append(f'<text x="{x_p + 10}" y="{(y_p5 + y_p6)/2 + 3:.1f}" font-size="9.3" class="sub" fill="#B45309">↓2 Conv</text>')

    # P5 -> P4 -> P3 -> P2 (top-down upsample)
    for y_hi, y_lo in [(y_p5, y_p4), (y_p4, y_p3), (y_p3, y_p2)]:
        parts.append(
            f'<line x1="{x_p}" y1="{y_hi + 16}" x2="{x_p}" y2="{y_lo - 12}" '
            f'stroke="#D97706" stroke-width="1.8" marker-end="url(#arrowAmber)"/>'
        )
        parts.append(f'<text x="{x_p + 9}" y="{(y_hi + y_lo)/2 + 3:.1f}" font-size="9.3" class="sub" fill="#B45309">↑2 Up</text>')

    for idx, (yc, nw, nh, dp, nname) in enumerate(n_levels):
        parts.append(iso_slab(x_n, yc, nw, nh, dp, "#FFEDD5", "#FDBA74", "#EA580C", 1.35, 11))
        parts.append(f'<text x="{x_n}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="title" fill="#9A3412">{nname}</text>')

        pw = p_levels[idx][1]
        lx0 = x_p + pw / 2 + 15
        lx1 = x_n - nw / 2 - 17
        mx = (lx0 + lx1) / 2
        parts.append(f'<line x1="{lx0:.1f}" y1="{yc}" x2="{mx - 12:.1f}" y2="{yc}" stroke="#EA580C" stroke-width="1.5"/>')
        parts.append(f'<line x1="{mx + 12:.1f}" y1="{yc}" x2="{lx1:.1f}" y2="{yc}" stroke="#EA580C" stroke-width="1.5" marker-end="url(#arrowOrange)"/>')
        parts.append(f'<circle cx="{mx:.1f}" cy="{yc}" r="11" fill="#FFFFFF" stroke="#EA580C" stroke-width="1.35"/>')
        parts.append(f'<text x="{mx:.1f}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="math" fill="#C2410C">λ</text>')

    for y_lo, y_hi in [(y_p2, y_p3), (y_p3, y_p4), (y_p4, y_p5), (y_p5, y_p6)]:
        parts.append(
            f'<line x1="{x_n}" y1="{y_lo - 12}" x2="{x_n}" y2="{y_hi + 16}" '
            f'stroke="#EA580C" stroke-width="1.8" marker-end="url(#arrowOrange)"/>'
        )
        parts.append(f'<text x="{x_n + 9}" y="{(y_lo + y_hi)/2 + 3:.1f}" font-size="9.3" class="sub" fill="#C2410C">↓2 Down</text>')

    # Proper subscripted adaptive fusion equation
    parts.append('''
  <rect x="518" y="424" width="166" height="21" rx="5" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1"/>
  <text x="601" y="438" text-anchor="middle" font-size="11" class="math" fill="#9A3412">
    F<tspan dy="2.5" font-size="8">i</tspan><tspan dy="-2.5"> = λP</tspan><tspan dy="-3.5" font-size="7.5">i</tspan><tspan dx="-3" dy="6" font-size="7.5" class="math-rm">td</tspan><tspan dy="-2.5"> + (1−λ)P</tspan><tspan dy="-3.5" font-size="7.5">i</tspan><tspan dx="-3" dy="6" font-size="7.5" class="math-rm">bu</tspan>
  </text>
''')

    # ===================== 3. SCRPG MODULE (BOTTOM MIDDLE) =====================
    # Clean arrow from P2 left-center (x=414) straight into Proto1 top (x=414), zero text crossing!
    parts.append(
        f'<line x1="414" y1="{y_p2 + 18}" x2="414" y2="504" stroke="#059669" stroke-width="1.9" marker-end="url(#arrowGreen)"/>'
    )
    # Optional high-res skip from Stage 1 -> Proto1 left side
    parts.append(
        f'<path d="M {x_swin + 74} {y_p2 + 8} C 312 {y_p2 + 38}, 322 531, 368 531" fill="none" stroke="#059669" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrowGreen)"/>'
    )

    scrpg_boxes = [
        (372, 508, 86, 46, "Proto1", "3× Conv3×3"),
        (482, 508, 112, 46, "SCConv", "SRU + CRU"),
        (626, 508, 84, 46, "Proto2", "Conv3×3+1×1"),
        (732, 508, 96, 46, "DySample", "Adaptive ×2"),
    ]
    for idx, (bx, by, bw, bh, btitle, bsub) in enumerate(scrpg_boxes):
        fill_c = "#A7F3D0" if idx in (1, 3) else "#D1FAE5"
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{fill_c}" stroke="#059669" stroke-width="1.4" filter="url(#cardShadow)"/>'
        )
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + 20}" text-anchor="middle" font-size="11.5" class="title" fill="#064E3B">{btitle}</text>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + 36}" text-anchor="middle" font-size="9.7" class="sub" fill="#047857">{bsub}</text>')
        if idx < len(scrpg_boxes) - 1:
            nx = scrpg_boxes[idx + 1][0]
            if idx == 1:
                # SCConv -> + node -> Proto2
                parts.append(f'<line x1="{bx + bw}" y1="{by + bh/2}" x2="603" y2="{by + bh/2}" stroke="#059669" stroke-width="1.6"/>')
                parts.append(f'<line x1="617" y1="{by + bh/2}" x2="{nx - 3}" y2="{by + bh/2}" stroke="#059669" stroke-width="1.6" marker-end="url(#arrowGreen)"/>')
            else:
                parts.append(
                    f'<line x1="{bx + bw}" y1="{by + bh/2}" x2="{nx - 3}" y2="{by + bh/2}" stroke="#059669" stroke-width="1.6" marker-end="url(#arrowGreen)"/>'
                )

    # Clean residual skip arching between Proto1 and + node (below the SCRPG pill!)
    parts.append(
        '<path d="M 458 515 L 470 515 L 470 499 L 610 499 L 610 521" fill="none" stroke="#047857" stroke-width="1.25" stroke-dasharray="3,2"/>'
        '<circle cx="610" cy="531" r="7" fill="#FFFFFF" stroke="#059669" stroke-width="1.3"/>'
        '<text x="610" y="534.8" text-anchor="middle" font-size="11" font-weight="700" fill="#059669">+</text>'
    )

    # ===================== 4. PREDICTION HEAD & MASK ASSEMBLY =====================
    parts.append(f'''
  <path d="M 818 {y_p6} C 836 {y_p6}, 834 238, 852 254 C 834 270, 836 {y_p2}, 818 {y_p2}"
        fill="none" stroke="#7C3AED" stroke-width="2.1" stroke-linecap="round"/>
  <line x1="852" y1="254" x2="914" y2="254" stroke="#7C3AED" stroke-width="1.9" marker-end="url(#arrowPurple)"/>

  <!-- Shared Prediction Head Card -->
  <rect x="918" y="194" width="154" height="120" rx="11" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.7" filter="url(#cardShadow)"/>
  <rect x="918" y="194" width="154" height="30" rx="11" fill="#EDE9FE"/>
  <rect x="918" y="212" width="154" height="12" fill="#EDE9FE"/>
  <text x="995" y="214" text-anchor="middle" font-size="12.5" class="title" fill="#4C1D95">Prediction Head</text>

  <rect x="932" y="232" width="126" height="21" rx="4" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="1"/>
  <text x="995" y="246.5" text-anchor="middle" font-size="10.5" class="label" fill="#5B21B6">Class Conf. (C)</text>

  <rect x="932" y="258" width="126" height="21" rx="4" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="1"/>
  <text x="995" y="272.5" text-anchor="middle" font-size="10.5" class="label" fill="#5B21B6">BBox Offsets (4)</text>

  <rect x="932" y="284" width="126" height="21" rx="4" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="1"/>
  <text x="995" y="298.5" text-anchor="middle" font-size="10.5" class="label" fill="#5B21B6">Mask Coeff. (k=32)</text>

  <!-- Fast NMS Box -->
  <rect x="945" y="346" width="100" height="32" rx="7" fill="#FFFFFF" stroke="#7C3AED" stroke-width="1.4" filter="url(#cardShadow)"/>
  <text x="995" y="366" text-anchor="middle" font-size="11.5" class="title" fill="#5B21B6">Fast NMS</text>
  <line x1="995" y1="314" x2="995" y2="342" stroke="#7C3AED" stroke-width="1.7" marker-end="url(#arrowPurple)"/>

  <!-- Mask Coefficients Vector Pill -->
  <rect x="912" y="402" width="166" height="38" rx="7" fill="#F5F3FF" stroke="#A78BFA" stroke-width="1.3"/>
  <text x="995" y="417" text-anchor="middle" font-size="10.2" class="tag" fill="#5B21B6">Instance Coefficients c ∈ ℝᵏ</text>
  <text x="995" y="432" text-anchor="middle" font-size="9.7" class="mono" fill="#6D28D9">[0.82, -0.31, …, 0.47]</text>
  <line x1="995" y1="378" x2="995" y2="398" stroke="#7C3AED" stroke-width="1.6" marker-end="url(#arrowPurple)"/>

  <!-- Prototype Masks Stack from SCRPG -->
  <line x1="828" y1="531" x2="884" y2="531" stroke="#059669" stroke-width="1.9" marker-end="url(#arrowGreen)"/>
  <g transform="translate(889, 494)" filter="url(#cardShadow)">
    <rect x="12" y="0" width="60" height="44" rx="4" fill="url(#protoGrad3)" stroke="#0F766E" stroke-width="1.1"/>
    <rect x="6" y="6" width="60" height="44" rx="4" fill="url(#protoGrad2)" stroke="#0F766E" stroke-width="1.1"/>
    <rect x="0" y="12" width="60" height="44" rx="4" fill="url(#protoGrad1)" stroke="#065F46" stroke-width="1.3"/>
    <ellipse cx="18" cy="34" rx="6" ry="12" fill="#A7F3D0" fill-opacity="0.7"/>
    <ellipse cx="34" cy="33" rx="7" ry="13" fill="#6EE7B7" fill-opacity="0.8"/>
    <ellipse cx="48" cy="35" rx="5.5" ry="11" fill="#34D399" fill-opacity="0.65"/>
  </g>
  <text x="925" y="561" text-anchor="middle" font-size="10.2" class="label" fill="#065F46">Prototypes P (k=32)</text>

  <!-- Linear Combination Node (centered cleanly) -->
  <circle cx="1058" cy="524" r="20" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.7" filter="url(#cardShadow)"/>
  <text x="1058" y="529" text-anchor="middle" font-size="16" font-weight="700" fill="#0F172A">⊗</text>
  <text x="1058" y="558" text-anchor="middle" font-size="10.5" class="math">σ(P · c<tspan dy="-3" font-size="7.5" class="math-rm">T</tspan><tspan dy="3">)</tspan></text>

  <!-- Arrows into Linear Combination: clean elbow from Coefficients center (995) -> 1058 -->
  <line x1="963" y1="524" x2="1034" y2="524" stroke="#059669" stroke-width="1.8" marker-end="url(#arrowGreen)"/>
  <path d="M 995 440 L 995 466 L 1058 466 L 1058 500" fill="none" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrowPurple)"/>

  <!-- Crop & Threshold Box -->
  <rect x="1116" y="501" width="112" height="46" rx="8" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.5" filter="url(#cardShadow)"/>
  <text x="1172" y="521" text-anchor="middle" font-size="11.5" class="title">Crop &amp; Thresh</text>
  <text x="1172" y="537" text-anchor="middle" font-size="9.8" class="sub">Instance Masks</text>
  <line x1="1078" y1="524" x2="1112" y2="524" stroke="#0F172A" stroke-width="1.7" marker-end="url(#arrowSlate)"/>

  <!-- Arrows to Final Output -->
  <path d="M 1072 254 L 1136 254" fill="none" stroke="#7C3AED" stroke-width="1.8" marker-end="url(#arrowPurple)"/>
  <path d="M 1228 524 L 1255 524 L 1255 344" fill="none" stroke="#0F172A" stroke-width="1.8" marker-end="url(#arrowSlate)"/>

  <!-- Final Instance Segmentation Output Card (Zero badge overlap!) -->
  <g transform="translate(1142, 168)" filter="url(#cardShadow)">
    <rect x="0" y="0" width="194" height="170" rx="10" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.6"/>
    <rect x="10" y="10" width="174" height="120" rx="6" fill="url(#sceneBg)" stroke="#94A3B8" stroke-width="1"/>

    <!-- Small object (Frisbee) clearly separated in top-right sky -->
    <rect x="134" y="15" width="38" height="15" rx="2" fill="none" stroke="#D97706" stroke-width="1.3"/>
    <ellipse cx="153" cy="22.5" rx="11" ry="3.6" fill="#F59E0B" fill-opacity="0.88"/>

    <!-- Segmented Instance 1 (Blue) -->
    <rect x="17" y="42" width="44" height="76" rx="2" fill="none" stroke="#2563EB" stroke-width="1.5"/>
    <rect x="17" y="29" width="52" height="13" rx="2" fill="#2563EB"/>
    <text x="43" y="38.2" text-anchor="middle" font-size="7.8" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">person 0.96</text>
    <circle cx="39" cy="56" r="8" fill="#3B82F6" fill-opacity="0.72"/>
    <rect x="27" y="65" width="24" height="46" rx="7" fill="#3B82F6" fill-opacity="0.72"/>

    <!-- Segmented Instance 2 (Emerald) -->
    <rect x="73" y="34" width="46" height="84" rx="2" fill="none" stroke="#059669" stroke-width="1.5"/>
    <rect x="73" y="21" width="52" height="13" rx="2" fill="#059669"/>
    <text x="99" y="30.2" text-anchor="middle" font-size="7.8" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">person 0.94</text>
    <circle cx="96" cy="49" r="9" fill="#10B981" fill-opacity="0.72"/>
    <rect x="82" y="59" width="28" height="52" rx="8" fill="#10B981" fill-opacity="0.72"/>

    <!-- Segmented Instance 3 (Coral) -->
    <rect x="129" y="48" width="46" height="70" rx="2" fill="none" stroke="#E11D48" stroke-width="1.5"/>
    <rect x="126" y="35" width="52" height="13" rx="2" fill="#E11D48"/>
    <text x="152" y="44.2" text-anchor="middle" font-size="7.8" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">person 0.91</text>
    <circle cx="152" cy="61" r="7.5" fill="#F43F5E" fill-opacity="0.72"/>
    <rect x="141" y="69" width="22" height="42" rx="6" fill="#F43F5E" fill-opacity="0.72"/>

    <text x="97" y="148" text-anchor="middle" font-size="11.5" class="title">Instance Segmentation</text>
    <text x="97" y="162" text-anchor="middle" font-size="9.5" class="sub">32.3 Mask AP · 35.2 FPS (RTX 3090)</text>
  </g>

  <!-- ===================== LEGEND BAR ===================== -->
  <rect x="26" y="586" width="1328" height="44" rx="9" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.2"/>
  <g transform="translate(64, 601)">
    <rect x="0" y="0" width="22" height="14" rx="3" fill="#1D4ED8"/>
    <text x="30" y="11" font-size="11.5" class="label">Linear Embedding</text>

    <rect x="176" y="0" width="22" height="14" rx="3" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.3"/>
    <text x="206" y="11" font-size="11.5" class="label">Swin Transformer Block</text>

    <rect x="386" y="0" width="22" height="14" rx="3" fill="#FEF3C7" stroke="#D97706" stroke-width="1.3"/>
    <text x="416" y="11" font-size="11.5" class="label">Top-Down Pyramid (P₆–P₂)</text>

    <rect x="614" y="0" width="22" height="14" rx="3" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.3"/>
    <text x="644" y="11" font-size="11.5" class="label">Bottom-Up Adaptive Fusion (N₂–N₆)</text>

    <rect x="892" y="0" width="22" height="14" rx="3" fill="#D1FAE5" stroke="#059669" stroke-width="1.3"/>
    <text x="922" y="11" font-size="11.5" class="label">SCRPG Prototype Branch</text>

    <rect x="1106" y="0" width="22" height="14" rx="3" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.3"/>
    <text x="1136" y="11" font-size="11.5" class="label">Prediction &amp; Assembly</text>
  </g>
</svg>''')

    return "\n".join(parts)


def build_scrpg_svg() -> str:
    """Figure 2: SCRPG Module Detailed Architecture (SRU + CRU + DySample)."""
    W, H = 1280, 440

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .title {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 700; fill: #0F172A; }}
      .label {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #1E293B; }}
      .sub {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #475569; }}
      .math {{ font-family: "STIX Two Math", "STIX Two Text", Georgia, serif; font-style: italic; fill: #1E293B; }}
      .math-rm {{ font-family: "STIX Two Text", Georgia, serif; font-style: normal; }}
      .mono {{ font-family: "Menlo", "SF Mono", monospace; fill: #334155; }}
    </style>
    <filter id="sh" x="-8%" y="-8%" width="116%" height="120%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#334155"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#2563EB"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#059669"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <rect x="20" y="20" width="1240" height="400" rx="16" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  <rect x="42" y="34" width="548" height="30" rx="8" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.2"/>
  <text x="316" y="54" text-anchor="middle" font-size="14" class="title" fill="#065F46">Spatial and Channel Reconstruction Prototype Generation (SCRPG)</text>

  <!-- Input Tensor Badge -->
  <rect x="40" y="196" width="96" height="58" rx="9" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5" filter="url(#sh)"/>
  <text x="88" y="220" text-anchor="middle" font-size="12" class="title" fill="#92400E">P2 Feature</text>
  <text x="88" y="238" text-anchor="middle" font-size="10.2" class="mono" fill="#B45309">256×H×W</text>
  <line x1="136" y1="225" x2="162" y2="225" stroke="#334155" stroke-width="1.8" marker-end="url(#arrDark)"/>

  <!-- Proto1 Block -->
  <rect x="166" y="188" width="108" height="74" rx="10" fill="#D1FAE5" stroke="#059669" stroke-width="1.6" filter="url(#sh)"/>
  <text x="220" y="216" text-anchor="middle" font-size="13" class="title" fill="#064E3B">Proto1</text>
  <text x="220" y="234" text-anchor="middle" font-size="10.2" class="sub" fill="#047857">3× Conv3×3</text>
  <text x="220" y="248" text-anchor="middle" font-size="10.2" class="sub" fill="#047857">+ ReLU</text>

  <!-- Residual Skip Connection -->
  <path d="M 220 188 L 220 96 L 832 96 L 832 205" fill="none" stroke="#059669" stroke-width="1.9" stroke-dasharray="5,3" marker-end="url(#arrGreen)"/>
  <rect x="466" y="83" width="144" height="24" rx="12" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1.2"/>
  <text x="538" y="99" text-anchor="middle" font-size="10.8" class="label" fill="#047857">Identity Residual Skip</text>

  <line x1="274" y1="225" x2="304" y2="225" stroke="#2563EB" stroke-width="1.8" marker-end="url(#arrBlue)"/>

  <!-- ============ SRU BOX ============ -->
  <rect x="308" y="128" width="222" height="224" rx="12" fill="#EFF6FF" stroke="#60A5FA" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="419" y="150" text-anchor="middle" font-size="12.2" class="title" fill="#1E40AF">Spatial Reconstruction (SRU)</text>

  <rect x="328" y="166" width="182" height="44" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.4" filter="url(#sh)"/>
  <text x="419" y="185" text-anchor="middle" font-size="11.5" class="label" fill="#1E3A8A">Spatial Separate</text>
  <text x="419" y="200" text-anchor="middle" font-size="9.6" class="sub">GN Gate → W₁ (Info) / W₂ (Redund)</text>

  <path d="M 380 210 L 380 242" fill="none" stroke="#2563EB" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <path d="M 458 210 L 458 242" fill="none" stroke="#2563EB" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <text x="366" y="230" text-anchor="end" font-size="10.2" class="math" fill="#1D4ED8">X<tspan dy="2.5" font-size="7.5" class="math-rm">1</tspan><tspan dx="-4" dy="-6" font-size="7.5">w</tspan></text>
  <text x="472" y="230" text-anchor="start" font-size="10.2" class="math" fill="#1D4ED8">X<tspan dy="2.5" font-size="7.5" class="math-rm">2</tspan><tspan dx="-4" dy="-6" font-size="7.5">w</tspan></text>

  <rect x="328" y="246" width="182" height="48" rx="8" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.4" filter="url(#sh)"/>
  <text x="419" y="266" text-anchor="middle" font-size="11.5" class="label" fill="#1E3A8A">Spatial Reconstruct</text>
  <text x="419" y="282" text-anchor="middle" font-size="9.6" class="sub">Cross-Add &amp; Concatenation</text>

  <text x="419" y="330" text-anchor="middle" font-size="11.2" class="math" fill="#1E3A8A">
    F<tspan dy="2.5" font-size="8" class="math-rm">spatial</tspan><tspan dy="-2.5"> = α · </tspan><tspan class="math-rm">Conv</tspan><tspan dy="2.5" font-size="8" class="math-rm">adapt</tspan><tspan dy="-2.5">(F) + β · F</tspan>
  </text>

  <line x1="530" y1="225" x2="558" y2="225" stroke="#0D9488" stroke-width="1.8" marker-end="url(#arrTeal)"/>

  <!-- ============ CRU BOX ============ -->
  <rect x="562" y="128" width="234" height="224" rx="12" fill="#F0FDFA" stroke="#2DD4BF" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="679" y="150" text-anchor="middle" font-size="12.2" class="title" fill="#115E59">Channel Reconstruction (CRU)</text>

  <rect x="582" y="162" width="194" height="36" rx="7" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.35" filter="url(#sh)"/>
  <text x="679" y="179" text-anchor="middle" font-size="11.2" class="label" fill="#134E4A">Channel Split</text>
  <text x="679" y="192" text-anchor="middle" font-size="9.3" class="sub">αC Upper (Rich) · (1−α)C Lower</text>

  <line x1="636" y1="198" x2="636" y2="215" stroke="#0D9488" stroke-width="1.5" marker-end="url(#arrTeal)"/>
  <line x1="722" y1="198" x2="722" y2="215" stroke="#0D9488" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <rect x="582" y="219" width="194" height="38" rx="7" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.35" filter="url(#sh)"/>
  <text x="679" y="236" text-anchor="middle" font-size="11.2" class="label" fill="#134E4A">Channel Transform</text>
  <text x="679" y="250" text-anchor="middle" font-size="9.3" class="sub">GWC + PWC (Upper) | 1×1 PWC (Lower)</text>

  <line x1="636" y1="257" x2="636" y2="274" stroke="#0D9488" stroke-width="1.5" marker-end="url(#arrTeal)"/>
  <line x1="722" y1="257" x2="722" y2="274" stroke="#0D9488" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <rect x="582" y="278" width="194" height="36" rx="7" fill="#99F6E4" stroke="#0D9488" stroke-width="1.35" filter="url(#sh)"/>
  <text x="679" y="295" text-anchor="middle" font-size="11.2" class="label" fill="#134E4A">Channel Fuse</text>
  <text x="679" y="308" text-anchor="middle" font-size="9.3" class="sub">GAP + Softmax Channel Attention</text>

  <text x="679" y="338" text-anchor="middle" font-size="11.0" class="math" fill="#115E59">
    F<tspan dy="2.5" font-size="7.8" class="math-rm">ch</tspan><tspan dy="-2.5"> = γ·σ(W</tspan><tspan dy="2.5" font-size="7.8">c</tspan><tspan dy="-2.5">·F</tspan><tspan dy="2.5" font-size="7.8" class="math-rm">sp</tspan><tspan dy="-2.5">) + δ·F</tspan><tspan dy="2.5" font-size="7.8" class="math-rm">sp</tspan>
  </text>

  <!-- Residual Addition Node -->
  <line x1="796" y1="225" x2="813" y2="225" stroke="#059669" stroke-width="1.8" marker-end="url(#arrGreen)"/>
  <circle cx="832" cy="225" r="16" fill="#FFFFFF" stroke="#059669" stroke-width="1.8" filter="url(#sh)"/>
  <text x="832" y="231" text-anchor="middle" font-size="19" font-weight="700" fill="#059669">+</text>
  <line x1="848" y1="225" x2="872" y2="225" stroke="#059669" stroke-width="1.8" marker-end="url(#arrGreen)"/>

  <!-- Proto2 Block -->
  <rect x="876" y="188" width="106" height="74" rx="10" fill="#D1FAE5" stroke="#059669" stroke-width="1.6" filter="url(#sh)"/>
  <text x="929" y="216" text-anchor="middle" font-size="13" class="title" fill="#064E3B">Proto2</text>
  <text x="929" y="234" text-anchor="middle" font-size="10.2" class="sub" fill="#047857">Conv3×3 + ReLU</text>
  <text x="929" y="248" text-anchor="middle" font-size="10.2" class="sub" fill="#047857">Conv1×1 → k=32</text>

  <line x1="982" y1="225" x2="1008" y2="225" stroke="#D97706" stroke-width="1.8" marker-end="url(#arrAmber)"/>

  <!-- DySample Block -->
  <rect x="1012" y="146" width="138" height="162" rx="12" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.6" filter="url(#sh)"/>
  <text x="1081" y="170" text-anchor="middle" font-size="12.8" class="title" fill="#92400E">DySample</text>
  <text x="1081" y="186" text-anchor="middle" font-size="9.6" class="sub" fill="#B45309">Dynamic Upsampling (×2)</text>

  <rect x="1024" y="198" width="114" height="34" rx="6" fill="#FEF3C7" stroke="#D97706" stroke-width="1.2"/>
  <text x="1081" y="213" text-anchor="middle" font-size="10" class="label" fill="#92400E">Offset Generator</text>
  <text x="1081" y="226" text-anchor="middle" font-size="9.2" class="sub">Scope-Aware ∇F</text>

  <rect x="1024" y="242" width="114" height="34" rx="6" fill="#FDE68A" stroke="#D97706" stroke-width="1.2"/>
  <text x="1081" y="257" text-anchor="middle" font-size="10" class="label" fill="#92400E">Point Sampling</text>
  <text x="1081" y="270" text-anchor="middle" font-size="9.2" class="sub">grid_sample (×2)</text>

  <text x="1081" y="297" text-anchor="middle" font-size="9.6" class="math" fill="#92400E">
    M = σ(W<tspan dy="2" font-size="7">s</tspan><tspan dy="-2">·</tspan><tspan class="math-rm">DySample</tspan>(F))
  </text>

  <line x1="1150" y1="225" x2="1170" y2="225" stroke="#334155" stroke-width="1.8" marker-end="url(#arrDark)"/>

  <!-- Output Prototype Masks -->
  <rect x="1174" y="186" width="72" height="78" rx="9" fill="#065F46" stroke="#064E3B" stroke-width="1.5" filter="url(#sh)"/>
  <text x="1210" y="214" text-anchor="middle" font-size="11.5" font-weight="700" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">Proto</text>
  <text x="1210" y="230" text-anchor="middle" font-size="11.5" font-weight="700" font-family="Helvetica Neue, Arial, sans-serif" fill="#FFFFFF">Masks</text>
  <text x="1210" y="250" text-anchor="middle" font-size="9.5" font-family="Menlo, monospace" fill="#A7F3D0">32×2H×2W</text>

  <!-- Bottom Caption Strip -->
  <rect x="40" y="370" width="1200" height="32" rx="7" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>
  <text x="640" y="390" text-anchor="middle" font-size="11" class="sub">
    SCRPG suppresses spatial &amp; channel redundancy via SRU + CRU (SCConv) with identity residual preservation, then adaptively upsamples boundary-rich regions via DySample.
  </text>
</svg>'''


def build_tradeoff_svg() -> str:
    """Figure 3: COCO Speed vs. Mask AP Trade-off (NeurIPS/CVPR scatter + Pareto curve)."""
    W, H = 820, 500
    px0, py0, px1, py1 = 90, 56, 775, 425
    pw, ph = px1 - px0, py1 - py0

    x_min, x_max = 5.0, 40.0
    y_min, y_max = 26.0, 43.0

    def sx(x: float) -> float:
        return px0 + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return py1 - (y - y_min) / (y_max - y_min) * ph

    # Carefully placed non-overlapping label offsets (dx, dy, anchor)
    models = [
        ("Max-DeepLab", 10.5, 40.3, "#64748B", "square", (14, -4, "start")),
        ("MaskFormer", 11.4, 37.5, "#64748B", "square", (20, -10, "start")),
        ("BlendMask", 18.6, 31.6, "#2563EB", "circle", (0, -28, "middle")),
        ("CondInst", 27.8, 31.6, "#0D9488", "circle", (-12, 24, "end")),
        ("YOLACT", 33.5, 29.8, "#D97706", "circle", (0, 26, "middle")),
        ("SCProtoNet (Ours)", 35.2, 32.3, "#DC2626", "star", (0, -36, "middle")),
    ]

    grid = []
    for xv in range(5, 45, 5):
        gx = sx(xv)
        grid.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py1}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>')
        grid.append(f'<text x="{gx:.1f}" y="{py1 + 22}" text-anchor="middle" font-size="12" class="tick">{xv}</text>')
    for yv in [26, 28, 30, 32, 34, 36, 38, 40, 42]:
        gy = sy(yv)
        grid.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>')
        grid.append(f'<text x="{px0 - 12}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" class="tick">{yv}</text>')

    p_path = f"M {sx(10.5):.1f} {sy(40.3):.1f} C {sx(11.0):.1f} {sy(35.8):.1f}, {sx(21.5):.1f} {sy(33.2):.1f}, {sx(35.2):.1f} {sy(32.3):.1f}"
    rt_x = sx(30.0)

    markers = []
    for name, fps, ap, color, shape, (dx, dy, anchor) in models:
        mx, my = sx(fps), sy(ap)
        if shape == "square":
            markers.append(
                f'<rect x="{mx - 6:.1f}" y="{my - 6:.1f}" width="12" height="12" rx="2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            )
        elif shape == "circle":
            markers.append(
                f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="6.5" fill="{color}" stroke="#FFFFFF" stroke-width="1.6"/>'
            )
        elif shape == "star":
            markers.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="16" fill="#FEE2E2" fill-opacity="0.75"/>')
            pts = []
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = 11.5 if k % 2 == 0 else 5.0
                pts.append(f"{mx + rad * math.cos(ang):.1f},{my + rad * math.sin(ang):.1f}")
            markers.append(
                f'<polygon points="{" ".join(pts)}" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            )

        font_w = "700" if "Ours" in name else "600"
        f_col = "#B91C1C" if "Ours" in name else "#1E293B"
        markers.append(
            f'<text x="{mx + dx:.1f}" y="{my + dy:.1f}" text-anchor="{anchor}" font-size="12.5" font-weight="{font_w}" font-family="Helvetica Neue, Arial, sans-serif" fill="{f_col}">{name}</text>'
        )
        sub_txt = f"{ap:.1f} AP @ {fps:.1f} FPS" if "Ours" in name else f"{ap:.1f} AP · {fps:.1f} FPS"
        sub_col = "#991B1B" if "Ours" in name else "#64748B"
        markers.append(
            f'<text x="{mx + dx:.1f}" y="{my + dy + 15:.1f}" text-anchor="{anchor}" font-size="10.2" font-weight="500" font-family="Helvetica Neue, Arial, sans-serif" fill="{sub_col}">{sub_txt}</text>'
        )

    yx, yy = sx(33.5), sy(29.8)
    ox, oy = sx(35.2), sy(32.3)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .title {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 700; fill: #0F172A; }}
      .axis {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #1E293B; }}
      .tick {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 500; fill: #475569; }}
    </style>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#DC2626"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <text x="{(px0 + px1)/2:.1f}" y="32" text-anchor="middle" font-size="16" class="title">Speed vs. Segmentation Accuracy Trade-off on COCO val2017</text>

  <!-- Real-time Zone (>= 30 FPS) -->
  <rect x="{rt_x:.1f}" y="{py0}" width="{px1 - rt_x:.1f}" height="{ph}" fill="#ECFDF5" fill-opacity="0.72"/>
  <line x1="{rt_x:.1f}" y1="{py0}" x2="{rt_x:.1f}" y2="{py1}" stroke="#10B981" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="{rt_x + 12:.1f}" y="{py0 + 12}" width="166" height="24" rx="6" fill="#D1FAE5" stroke="#6EE7B7" stroke-width="1"/>
  <text x="{rt_x + 95:.1f}" y="{py0 + 28}" text-anchor="middle" font-size="11.5" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#065F46">Real-Time Zone (≥ 30 FPS)</text>

  {"".join(grid)}

  <path d="{p_path}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5,4"/>

  <line x1="{yx + 3:.1f}" y1="{yy - 7:.1f}" x2="{ox - 4:.1f}" y2="{oy + 12:.1f}" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="3,2" marker-end="url(#arrRed)"/>
  <text x="{(yx + ox)/2 + 12:.1f}" y="{(yy + oy)/2 + 6:.1f}" font-size="10.5" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#DC2626">+2.5 AP</text>

  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#0F172A" stroke-width="1.6"/>
  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#0F172A" stroke-width="1.6"/>

  <text x="{(px0 + px1)/2:.1f}" y="{H - 22}" text-anchor="middle" font-size="13.5" class="axis">Inference Speed (FPS, NVIDIA RTX 3090)</text>
  <text x="28" y="{(py0 + py1)/2:.1f}" text-anchor="middle" font-size="13.5" class="axis" transform="rotate(-90 28 {(py0 + py1)/2:.1f})">COCO Mask AP (%)</text>

  {"".join(markers)}
</svg>'''


def main() -> None:
    figs = {
        "architecture.svg": build_architecture_svg(),
        "scrpg_module.svg": build_scrpg_svg(),
        "efficiency_tradeoff.svg": build_tradeoff_svg(),
    }
    for fname, content in figs.items():
        path = ASSETS_DIR / fname
        path.write_text(content, encoding="utf-8")
        render_svg(path, scale=3.0)


if __name__ == "__main__":
    main()
