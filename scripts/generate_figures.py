#!/usr/bin/env python3
"""
Generate flagship AI-research-blog-style vector figures (SVG, PDF, 300-DPI PNG) for SCProtoNet.

Design language inspired by Anthropic Research, OpenAI Technical Reports, and DeepMind papers:
  - Warm alabaster editorial canvas (#FAF9F5) with deep charcoal ink (#141413)
  - Crisp 1px hairline solid geometry (zero dashed-box clutter, zero heavy drop shadows)
  - Restrained semantic palette: Neutral Slate (backbone/standard), Warm Terracotta (our innovations),
    Muted Botanical Sage (prototype basis & dynamic sampling)
  - Editorial typography hierarchy: Georgia/STIX serif headings, Helvetica Neue clean sans body,
    Menlo uppercase tracked eyebrows & tensor shapes, STIX Two Math equations.
"""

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
        [rsvg, "-z", str(scale), "-b", "#FAF9F5", "-f", "png", "-o", str(png_path), str(svg_path)],
        check=True,
    )
    print(f"[ok] Rendered {svg_path.name} -> {pdf_path.name}, {png_path.name}")


def stacked_tensor_card(
    cx: float,
    cy: float,
    w: float,
    h: float,
    layers: int,
    fill_front: str,
    fill_back: str,
    stroke: str,
    label: str,
    sublabel: str = "",
    text_color: str = "#141413",
) -> str:
    """Draw a sleek flat-layered tensor block (DeepMind / Anthropic editorial style)."""
    dx, dy = 4.0, -3.5
    out = []
    for i in range(layers - 1, 0, -1):
        ox = cx - w / 2 + i * dx
        oy = cy - h / 2 + i * dy
        out.append(
            f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" '
            f'fill="{fill_back}" stroke="{stroke}" stroke-width="0.95" stroke-opacity="0.72"/>'
        )
    fx, fy = cx - w / 2, cy - h / 2
    out.append(
        f'<rect x="{fx:.1f}" y="{fy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5" '
        f'fill="{fill_front}" stroke="{stroke}" stroke-width="1.2"/>'
    )
    if sublabel:
        out.append(
            f'<text x="{cx:.1f}" y="{cy - 1.5:.1f}" text-anchor="middle" font-size="11" '
            f'class="sans-med" fill="{text_color}">{label}</text>'
        )
        out.append(
            f'<text x="{cx:.1f}" y="{cy + 11.5:.1f}" text-anchor="middle" font-size="9" '
            f'class="mono-muted">{sublabel}</text>'
        )
    else:
        out.append(
            f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" font-size="11.2" '
            f'class="sans-med" fill="{text_color}">{label}</text>'
        )
    return "\n".join(out)


def build_architecture_svg() -> str:
    """Figure 1: SCProtoNet Architecture in Anthropic/OpenAI/DeepMind editorial style."""
    W, H = 1440, 740

    # Vertical centers for pyramid levels (aligned cleanly across Backbone, Sim-BFF P, Sim-BFF N)
    y6 = 178
    y5 = 248
    y4 = 322
    y3 = 398
    y2 = 476

    x_bb = 190
    x_p = 472
    x_n = 736

    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif-title {{ font-family: "Georgia", "STIX Two Text", serif; font-weight: 400; fill: #141413; }}
      .serif-sec {{ font-family: "Georgia", "STIX Two Text", serif; font-weight: 400; fill: #141413; }}
      .sans {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #262523; }}
      .sans-med {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 500; fill: #141413; }}
      .sans-semi {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #141413; }}
      .sans-sub {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #5E5D59; }}
      .eyebrow {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 600; letter-spacing: 1.2px; fill: #73716A; }}
      .mono {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 400; fill: #4A4945; }}
      .mono-muted {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 400; fill: #73716A; }}
      .math {{ font-family: "STIX Two Math", "STIX Two Text", Georgia, serif; font-style: italic; fill: #141413; }}
      .math-rm {{ font-family: "STIX Two Text", Georgia, serif; font-style: normal; }}
    </style>

    <!-- Sleek editorial arrowheads -->
    <marker id="arrInk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#4A4945"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#3B5B7C"/>
    </marker>
    <marker id="arrClay" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#C86446"/>
    </marker>
    <marker id="arrSage" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#3F7260"/>
    </marker>

    <linearGradient id="protoMap1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#3F7260"/>
      <stop offset="55%" stop-color="#6FA08C"/>
      <stop offset="100%" stop-color="#274A43"/>
    </linearGradient>
    <linearGradient id="protoMap2" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#2D4F63"/>
      <stop offset="60%" stop-color="#5B8FA3"/>
      <stop offset="100%" stop-color="#96BEB0"/>
    </linearGradient>
  </defs>

  <!-- Warm Alabaster Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FAF9F5"/>

  <!-- ==================== EDITORIAL HEADER ==================== -->
  <text x="44" y="42" font-size="10.2" class="eyebrow">ARCHITECTURE OVERVIEW  ·  IJCNN 2025</text>
  <text x="44" y="72" font-size="23" class="serif-title">SCProtoNet: Spatial and Channel Reconstruction Prototype Network</text>
  <text x="44" y="94" font-size="12.2" class="sans-sub">Single-stage real-time instance segmentation coupling Swin-Tiny hierarchical encoding, adaptive bi-directional feature fusion (Sim-BFF), and reconstructed prototype generation (SCRPG).</text>
  <line x1="44" y1="108" x2="{W - 44}" y2="108" stroke="#E2DFD5" stroke-width="1"/>

  <!-- ==================== 4 EDITORIAL STAGE PANELS ==================== -->
  <!-- Panel 01: Backbone -->
  <rect x="44" y="124" width="290" height="548" rx="12" fill="#F3F1EA" stroke="#E2DFD5" stroke-width="1"/>
  <text x="64" y="148" font-size="9.5" class="eyebrow">01 · BACKBONE</text>
  <text x="64" y="168" font-size="15" class="serif-sec">Swin Transformer Tiny</text>

  <!-- Panel 02: Sim-BFF -->
  <rect x="352" y="124" width="498" height="410" rx="12" fill="#F3F1EA" stroke="#E2DFD5" stroke-width="1"/>
  <text x="372" y="148" font-size="9.5" class="eyebrow" fill="#9E4A31">02 · FEATURE FUSION</text>
  <text x="372" y="168" font-size="15" class="serif-sec">Simplified Bi-directional Fusion (Sim-BFF)</text>

  <!-- Panel 03: SCRPG (highlighted with subtle warm terracotta wash) -->
  <rect x="352" y="548" width="498" height="124" rx="12" fill="#F6ECE7" stroke="#DFBFB2" stroke-width="1"/>
  <text x="454" y="571" font-size="9.5" class="eyebrow" fill="#9E4A31">03 · PROTOTYPE GENERATION (SCRPG)</text>
  <text x="704" y="571" font-size="10.2" class="sans-sub" fill="#7D4A3B">SCConv + DySample</text>

  <!-- Panel 04: Decoding & Assembly -->
  <rect x="868" y="124" width="528" height="548" rx="12" fill="#F3F1EA" stroke="#E2DFD5" stroke-width="1"/>
  <text x="888" y="148" font-size="9.5" class="eyebrow">04 · DECODING &amp; MASK ASSEMBLY</text>
  <text x="888" y="168" font-size="15" class="serif-sec">Prediction Head &amp; Linear Combination</text>
''']

    # ==================== PANEL 01: INPUT + SWIN-TINY ====================
    # Minimalist geometric Input Image with Patch Grid (no cartoons!)
    parts.append(f'''
  <!-- Input Patch Grid Visual -->
  <g transform="translate(88, 580)">
    <rect x="0" y="0" width="204" height="58" rx="7" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.1"/>
    <!-- Subtle tonal scene blocks inside patch grid -->
    <path d="M 14 52 C 18 24, 52 20, 62 52 Z" fill="#DDE5ED"/>
    <path d="M 56 52 C 66 14, 118 12, 130 52 Z" fill="#E8D8D0"/>
    <path d="M 122 52 C 132 22, 174 22, 186 52 Z" fill="#D9E6DF"/>
    <!-- Clean 4x4 patch partition hairlines -->
    <g stroke="#FAF9F5" stroke-width="1">
      <line x1="34" y1="0" x2="34" y2="58"/><line x1="68" y1="0" x2="68" y2="58"/>
      <line x1="102" y1="0" x2="102" y2="58"/><line x1="136" y1="0" x2="136" y2="58"/>
      <line x1="170" y1="0" x2="170" y2="58"/>
      <line x1="0" y1="19.3" x2="204" y2="19.3"/><line x1="0" y1="38.6" x2="204" y2="38.6"/>
    </g>
    <rect x="0" y="0" width="204" height="58" rx="7" fill="none" stroke="#CFCBC0" stroke-width="1.1"/>
  </g>
  <text x="{x_bb}" y="655" text-anchor="middle" font-size="10" class="mono-muted">Input Image  [3, H, W]  ·  4×4 Patches</text>

  <!-- Linear Embedding Pill -->
  <rect x="112" y="534" width="156" height="24" rx="5" fill="#2D3A4B"/>
  <text x="{x_bb}" y="550" text-anchor="middle" font-size="10.5" font-weight="500" font-family="Helvetica Neue, Arial, sans-serif" fill="#FAF9F5">Linear Embedding (C=96)</text>
  <line x1="{x_bb}" y1="580" x2="{x_bb}" y2="562" stroke="#3B5B7C" stroke-width="1.3" marker-end="url(#arrSlate)"/>
  <line x1="{x_bb}" y1="534" x2="{x_bb}" y2="500" stroke="#3B5B7C" stroke-width="1.3" marker-end="url(#arrSlate)"/>
''')

    # 4 Swin-Tiny hierarchical stages
    bb_stages = [
        (y2, 136, 36, 2, "Stage 1 · ×2", "H/4 · 96"),
        (y3, 122, 34, 3, "Stage 2 · ×2", "H/8 · 192"),
        (y4, 108, 34, 4, "Stage 3 · ×6", "H/16 · 384"),
        (y5, 94, 32, 4, "Stage 4 · ×2", "H/32 · 768"),
    ]
    for i, (yc, w, h, n_lay, lbl, sub) in enumerate(bb_stages):
        parts.append(stacked_tensor_card(x_bb, yc, w, h, n_lay, "#FFFFFF", "#E6ECF2", "#8FA5BD", lbl, sub, "#1D2C3D"))
        if i < 3:
            y_up = bb_stages[i + 1][0]
            h_up = bb_stages[i + 1][2]
            parts.append(
                f'<line x1="{x_bb}" y1="{yc - h/2 - (n_lay-1)*3.5 - 2:.1f}" '
                f'x2="{x_bb}" y2="{y_up + h_up/2 + 4:.1f}" stroke="#3B5B7C" stroke-width="1.3" marker-end="url(#arrSlate)"/>'
            )
    parts.append(f'<text x="{x_bb + 10}" y="{(y2 + y3)/2 + 3:.1f}" font-size="9" class="sans-sub">Patch Merge</text>')

    # ==================== PANEL 02: SIM-BFF ====================
    # Subtle column subtitles inside Sim-BFF
    parts.append(f'''
  <text x="{x_p}" y="196" text-anchor="middle" font-size="9.5" class="eyebrow" fill="#5E5D59">TOP-DOWN SEMANTIC</text>
  <text x="{x_n}" y="196" text-anchor="middle" font-size="9.5" class="eyebrow" fill="#9E4A31">BOTTOM-UP ADAPTIVE</text>
''')

    # Shift y coordinates slightly down to leave crisp room below Sim-BFF header
    ys = [226, 286, 348, 412, 476]  # P6, P5, P4, P3, P2
    p_specs = [
        (ys[0], 68, 28, "P6", "H/64"),
        (ys[1], 82, 30, "P5", "H/32"),
        (ys[2], 96, 30, "P4", "H/16"),
        (ys[3], 110, 32, "P3", "H/8"),
        (ys[4], 124, 34, "P2", "H/4"),
    ]
    n_specs = [
        (ys[0], 68, 28, "N6"),
        (ys[1], 82, 30, "N5"),
        (ys[2], 96, 30, "N4"),
        (ys[3], 110, 32, "N3"),
        (ys[4], 124, 34, "N2"),
    ]

    # Lateral connections from Swin Stages 1..4 -> P2..P5 (smooth clean bezier/horizontal hairlines)
    bb_ys = [y2, y3, y4, y5]
    bb_ws = [136, 122, 108, 94]
    bb_lays = [2, 3, 4, 4]
    for idx in range(4):
        p_idx = 4 - idx
        x0 = x_bb + bb_ws[idx] / 2 + (bb_lays[idx] - 1) * 4.0 + 3
        y0 = bb_ys[idx]
        x1 = x_p - p_specs[p_idx][1] / 2 - 5
        y1 = p_specs[p_idx][0]
        mx = (x0 + x1) / 2
        parts.append(
            f'<path d="M {x0:.1f} {y0:.1f} C {mx:.1f} {y0:.1f}, {mx:.1f} {y1:.1f}, {x1:.1f} {y1:.1f}" '
            f'fill="none" stroke="#8C8A82" stroke-width="1.2" marker-end="url(#arrInk)"/>'
        )
    parts.append('<text x="342" y="468" text-anchor="middle" font-size="9" class="mono-muted">1×1</text>')

    # Draw Top-Down P6..P2 cards
    for yc, w, h, lbl, sc in p_specs:
        parts.append(
            f'<rect x="{x_p - w/2:.1f}" y="{yc - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" '
            f'fill="#FFFFFF" stroke="#B7C5D4" stroke-width="1.25"/>'
        )
        parts.append(
            f'<text x="{x_p - 12:.1f}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="sans-semi" fill="#1E3448">{lbl}</text>'
        )
        parts.append(
            f'<text x="{x_p + 15:.1f}" y="{yc + 3.5:.1f}" text-anchor="middle" font-size="8.8" class="mono-muted">{sc}</text>'
        )

    # P5 -> P6 (downsample)
    parts.append(
        f'<line x1="{x_p}" y1="{ys[1] - 15}" x2="{x_p}" y2="{ys[0] + 18}" stroke="#5E7790" stroke-width="1.25" marker-end="url(#arrSlate)"/>'
    )
    parts.append(f'<text x="{x_p + 8}" y="{(ys[0]+ys[1])/2 + 3:.1f}" font-size="8.8" class="mono-muted">↓2</text>')

    # Top-Down arrows P5 -> P4 -> P3 -> P2
    for a, b in [(1, 2), (2, 3), (3, 4)]:
        parts.append(
            f'<line x1="{x_p}" y1="{ys[a] + p_specs[a][2]/2}" x2="{x_p}" y2="{ys[b] - p_specs[b][2]/2 - 4}" '
            f'stroke="#3B5B7C" stroke-width="1.35" marker-end="url(#arrSlate)"/>'
        )
    parts.append(f'<text x="{x_p + 8}" y="{(ys[2]+ys[3])/2 + 3:.1f}" font-size="8.8" class="mono-muted">↑2 Up</text>')

    # Draw Bottom-Up N6..N2 cards + terracotta adaptive lambda bridges
    for idx, (yc, w, h, lbl) in enumerate(n_specs):
        parts.append(
            f'<rect x="{x_n - w/2:.1f}" y="{yc - h/2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" '
            f'fill="#FBF3EF" stroke="#D99882" stroke-width="1.25"/>'
        )
        parts.append(
            f'<text x="{x_n}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="sans-semi" fill="#8C3B22">{lbl}</text>'
        )

        # Horizontal bridge P_i -> lambda -> N_i
        lx0 = x_p + p_specs[idx][1] / 2
        lx1 = x_n - w / 2 - 4
        mx = (lx0 + lx1) / 2
        parts.append(f'<line x1="{lx0:.1f}" y1="{yc}" x2="{mx - 12:.1f}" y2="{yc}" stroke="#C86446" stroke-width="1.25"/>')
        parts.append(
            f'<line x1="{mx + 12:.1f}" y1="{yc}" x2="{lx1:.1f}" y2="{yc}" stroke="#C86446" stroke-width="1.25" marker-end="url(#arrClay)"/>'
        )
        parts.append(f'<circle cx="{mx:.1f}" cy="{yc}" r="11" fill="#FFFFFF" stroke="#C86446" stroke-width="1.2"/>')
        parts.append(f'<text x="{mx:.1f}" y="{yc + 4:.1f}" text-anchor="middle" font-size="11.5" class="math" fill="#B24E32">λ</text>')

    # Bottom-Up arrows N2 -> N3 -> N4 -> N5 -> N6
    for a, b in [(4, 3), (3, 2), (2, 1), (1, 0)]:
        parts.append(
            f'<line x1="{x_n}" y1="{ys[a] - n_specs[a][2]/2}" x2="{x_n}" y2="{ys[b] + n_specs[b][2]/2 + 4}" '
            f'stroke="#C86446" stroke-width="1.35" marker-end="url(#arrClay)"/>'
        )
    parts.append(f'<text x="{x_n + 8}" y="{(ys[3]+ys[2])/2 + 3:.1f}" font-size="8.8" class="mono-muted" fill="#9E4A31">↓2 Down</text>')

    # Clean equation strip at base of Sim-BFF
    parts.append('''
  <rect x="498" y="502" width="212" height="22" rx="11" fill="#FFFFFF" stroke="#E2DFD5" stroke-width="1"/>
  <text x="604" y="517" text-anchor="middle" font-size="11.2" class="math" fill="#262523">
    F<tspan dy="2.5" font-size="8">i</tspan><tspan dy="-2.5"> = λ</tspan><tspan dy="2.5" font-size="8">i</tspan><tspan dy="-2.5">P</tspan><tspan dy="-3.5" font-size="7.5">i</tspan><tspan dx="-3" dy="6" font-size="7.5" class="math-rm">td</tspan><tspan dy="-2.5"> + (1 − λ</tspan><tspan dy="2.5" font-size="8">i</tspan><tspan dy="-2.5">)P</tspan><tspan dy="-3.5" font-size="7.5">i</tspan><tspan dx="-3" dy="6" font-size="7.5" class="math-rm">bu</tspan>
  </text>
''')

    # ==================== PANEL 03: SCRPG ====================
    # Clean orthogonal route from P2 -> Proto1, plus Stage 1 fine skip
    parts.append(
        f'<path d="M {x_p - 46} {ys[4] + 17} L {x_p - 46} 596" fill="none" stroke="#C86446" stroke-width="1.4" marker-end="url(#arrClay)"/>'
    )
    parts.append(
        f'<path d="M {x_bb + 72} {y2 + 6} L 344 {y2 + 6} Q 344 622, 376 622" fill="none" stroke="#8C8A82" stroke-width="1.15" stroke-dasharray="3,3" marker-end="url(#arrInk)"/>'
    )

    scrpg_nodes = [
        (380, 600, 92, 46, "Proto1", "3× Conv3×3", "#FFFFFF", "#CFCBC0", "#141413"),
        (494, 600, 112, 46, "SCConv", "SRU + CRU", "#FFFFFF", "#C86446", "#9E4A31"),
        (638, 600, 88, 46, "Proto2", "Conv3×3+1×1", "#FFFFFF", "#CFCBC0", "#141413"),
        (744, 600, 92, 46, "DySample", "Adaptive ×2", "#E8F0EC", "#3F7260", "#2A5445"),
    ]
    for idx, (bx, by, bw, bh, title, sub, fill, stroke, tcol) in enumerate(scrpg_nodes):
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.25"/>'
        )
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + 20}" text-anchor="middle" font-size="11.2" class="sans-semi" fill="{tcol}">{title}</text>')
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + 36}" text-anchor="middle" font-size="9.2" class="mono-muted">{sub}</text>')
        if idx == 0:
            parts.append(f'<line x1="{bx+bw}" y1="{by+bh/2}" x2="{scrpg_nodes[1][0]-4}" y2="{by+bh/2}" stroke="#C86446" stroke-width="1.3" marker-end="url(#arrClay)"/>')
        elif idx == 1:
            parts.append(f'<line x1="{bx+bw}" y1="{by+bh/2}" x2="613" y2="{by+bh/2}" stroke="#C86446" stroke-width="1.3"/>')
            parts.append(f'<line x1="627" y1="{by+bh/2}" x2="{scrpg_nodes[2][0]-4}" y2="{by+bh/2}" stroke="#C86446" stroke-width="1.3" marker-end="url(#arrClay)"/>')
        elif idx == 2:
            parts.append(f'<line x1="{bx+bw}" y1="{by+bh/2}" x2="{scrpg_nodes[3][0]-4}" y2="{by+bh/2}" stroke="#3F7260" stroke-width="1.3" marker-end="url(#arrSage)"/>')

    # Clean residual arch over SCConv
    parts.append('''
  <path d="M 472 606 L 481 606 L 481 587 L 620 587 L 620 612" fill="none" stroke="#9E4A31" stroke-width="1.15" stroke-dasharray="3,2"/>
  <circle cx="620" cy="623" r="7.5" fill="#FFFFFF" stroke="#C86446" stroke-width="1.2"/>
  <text x="620" y="626.8" text-anchor="middle" font-size="11" class="sans-semi" fill="#C86446">+</text>
''')

    # ==================== PANEL 04: PREDICTION HEAD & MASK ASSEMBLY ====================
    # Clean vertical collector rail for N2..N6 (much sleeker than a curly brace!)
    rail_x = 834
    for idx, yc in enumerate(ys):
        nx1 = x_n + n_specs[idx][1] / 2
        parts.append(f'<line x1="{nx1:.1f}" y1="{yc}" x2="{rail_x}" y2="{yc}" stroke="#C86446" stroke-width="1.15" stroke-opacity="0.7"/>')
    parts.append(f'<line x1="{rail_x}" y1="{ys[0]}" x2="{rail_x}" y2="{ys[4]}" stroke="#C86446" stroke-width="1.4"/>')
    parts.append(f'<line x1="{rail_x}" y1="348" x2="896" y2="348" stroke="#4A4945" stroke-width="1.4" marker-end="url(#arrInk)"/>')

    # Shared Prediction Head Card
    parts.append('''
  <rect x="900" y="280" width="164" height="136" rx="9" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.25"/>
  <text x="982" y="302" text-anchor="middle" font-size="11.5" class="sans-semi">Prediction Head</text>
  <line x1="914" y1="312" x2="1050" y2="312" stroke="#ECEAE2" stroke-width="1"/>

  <rect x="914" y="322" width="136" height="24" rx="5" fill="#F7F6F1" stroke="#E2DFD5" stroke-width="1"/>
  <text x="982" y="338" text-anchor="middle" font-size="10.2" class="sans-med">Class Scores  (C)</text>

  <rect x="914" y="352" width="136" height="24" rx="5" fill="#F7F6F1" stroke="#E2DFD5" stroke-width="1"/>
  <text x="982" y="368" text-anchor="middle" font-size="10.2" class="sans-med">BBox Offsets  (4)</text>

  <rect x="914" y="382" width="136" height="24" rx="5" fill="#F7EAE5" stroke="#DFAC9C" stroke-width="1"/>
  <text x="982" y="398" text-anchor="middle" font-size="10.2" class="sans-med" fill="#9E4A31">Mask Coeff.  (k=32)</text>

  <!-- Fast NMS -->
  <line x1="982" y1="416" x2="982" y2="444" stroke="#4A4945" stroke-width="1.3" marker-end="url(#arrInk)"/>
  <rect x="928" y="448" width="108" height="32" rx="7" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.2"/>
  <text x="982" y="468" text-anchor="middle" font-size="11" class="sans-semi">Fast NMS</text>

  <!-- Instance Coefficients Vector -->
  <line x1="982" y1="480" x2="982" y2="506" stroke="#C86446" stroke-width="1.3" marker-end="url(#arrClay)"/>
  <rect x="900" y="510" width="164" height="38" rx="7" fill="#FFFFFF" stroke="#DFAC9C" stroke-width="1.2"/>
  <text x="982" y="526" text-anchor="middle" font-size="9.5" class="mono-muted">Coefficients  c ∈ ℝ³²</text>
  <text x="982" y="541" text-anchor="middle" font-size="9.5" class="mono" fill="#9E4A31">[0.82, -0.31, …, 0.47]</text>

  <!-- Prototype Basis Stack from SCRPG -->
  <line x1="836" y1="623" x2="896" y2="623" stroke="#3F7260" stroke-width="1.4" marker-end="url(#arrSage)"/>
  <g transform="translate(902, 594)">
    <rect x="12" y="0" width="58" height="42" rx="5" fill="url(#protoMap2)" fill-opacity="0.7" stroke="#3F7260" stroke-width="1"/>
    <rect x="6" y="5" width="58" height="42" rx="5" fill="url(#protoMap1)" fill-opacity="0.82" stroke="#3F7260" stroke-width="1"/>
    <rect x="0" y="10" width="58" height="42" rx="5" fill="url(#protoMap1)" stroke="#2A5445" stroke-width="1.2"/>
    <path d="M 10 46 C 14 26, 26 24, 30 46 Z" fill="#FAF9F5" fill-opacity="0.32"/>
    <path d="M 28 46 C 32 22, 46 22, 50 46 Z" fill="#FAF9F5" fill-opacity="0.45"/>
  </g>
  <text x="937" y="661" text-anchor="middle" font-size="9.5" class="mono-muted">Prototypes P (k=32)</text>

  <!-- Linear Combination Node -->
  <line x1="976" y1="623" x2="1044" y2="623" stroke="#3F7260" stroke-width="1.35" marker-end="url(#arrSage)"/>
  <path d="M 982 548 L 982 574 L 1066 574 L 1066 599" fill="none" stroke="#C86446" stroke-width="1.35" marker-end="url(#arrClay)"/>
  <circle cx="1066" cy="623" r="19" fill="#FFFFFF" stroke="#141413" stroke-width="1.4"/>
  <text x="1066" y="628" text-anchor="middle" font-size="15.5" class="sans-semi">⊗</text>
  <text x="1066" y="657" text-anchor="middle" font-size="10.5" class="math">σ(P · c<tspan dy="-3" font-size="7.5" class="math-rm">T</tspan><tspan dy="3">)</tspan></text>

  <!-- Crop & Threshold -->
  <line x1="1085" y1="623" x2="1126" y2="623" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>
  <rect x="1130" y="601" width="114" height="44" rx="7" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.2"/>
  <text x="1187" y="620" text-anchor="middle" font-size="11" class="sans-semi">Crop &amp; Thresh</text>
  <text x="1187" y="635" text-anchor="middle" font-size="9.2" class="mono-muted">Binary Masks</text>

  <!-- Connections to Final Editorial Output Card -->
  <line x1="1064" y1="348" x2="1136" y2="348" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>
  <path d="M 1244 623 L 1260 623 L 1260 452" fill="none" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>

  <!-- Final Editorial Instance Segmentation Output Card (Abstract topographic masks, zero stick figures!) -->
  <g transform="translate(1142, 234)">
    <rect x="0" y="0" width="232" height="212" rx="10" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.25"/>
    <text x="16" y="22" font-size="9.2" class="eyebrow">INSTANCE OUTPUT</text>

    <!-- Visual Frame -->
    <rect x="14" y="32" width="204" height="128" rx="6" fill="#F5F4EE" stroke="#E2DFD5" stroke-width="1"/>

    <!-- Subtle grid ticks -->
    <g stroke="#E6E3DA" stroke-width="0.7">
      <line x1="65" y1="32" x2="65" y2="160"/><line x1="116" y1="32" x2="116" y2="160"/><line x1="167" y1="32" x2="167" y2="160"/>
      <line x1="14" y1="74" x2="218" y2="74"/><line x1="14" y1="118" x2="218" y2="118"/>
    </g>

    <!-- Smooth Organic Instance Mask 1 (Slate) -->
    <path d="M 26 148 C 26 102, 42 78, 56 80 C 70 82, 76 112, 74 148 Z" fill="#3B6EA5" fill-opacity="0.32" stroke="#3B6EA5" stroke-width="1.4"/>
    <rect x="24" y="76" width="52" height="74" rx="2" fill="none" stroke="#3B6EA5" stroke-width="1.15" stroke-dasharray="3,2"/>
    <rect x="24" y="62" width="58" height="14" rx="3" fill="#2D4F75"/>
    <text x="53" y="72" text-anchor="middle" font-size="8.2" font-family="Menlo, monospace" fill="#FAF9F5">inst·1 0.96</text>

    <!-- Smooth Organic Instance Mask 2 (Terracotta) -->
    <path d="M 78 150 C 82 88, 102 64, 120 68 C 138 72, 144 106, 140 150 Z" fill="#C86446" fill-opacity="0.32" stroke="#C86446" stroke-width="1.4"/>
    <rect x="76" y="64" width="66" height="88" rx="2" fill="none" stroke="#C86446" stroke-width="1.15" stroke-dasharray="3,2"/>
    <rect x="76" y="50" width="58" height="14" rx="3" fill="#B24E32"/>
    <text x="105" y="60" text-anchor="middle" font-size="8.2" font-family="Menlo, monospace" fill="#FAF9F5">inst·2 0.94</text>

    <!-- Smooth Organic Instance Mask 3 (Sage) -->
    <path d="M 146 148 C 148 104, 166 86, 182 88 C 198 90, 204 114, 202 148 Z" fill="#3F7260" fill-opacity="0.34" stroke="#3F7260" stroke-width="1.4"/>
    <rect x="144" y="84" width="60" height="66" rx="2" fill="none" stroke="#3F7260" stroke-width="1.15" stroke-dasharray="3,2"/>
    <rect x="144" y="70" width="58" height="14" rx="3" fill="#2F594A"/>
    <text x="173" y="80" text-anchor="middle" font-size="8.2" font-family="Menlo, monospace" fill="#FAF9F5">inst·3 0.91</text>

    <!-- Metric Footer -->
    <text x="16" y="182" font-size="11.5" class="sans-semi">Real-Time Segmentation</text>
    <text x="16" y="198" font-size="9.5" class="mono-muted">32.3 Mask AP  ·  35.2 FPS (RTX 3090)</text>
  </g>

  <!-- ==================== EDITORIAL FOOTER LEGEND ==================== -->
  <line x1="44" y1="690" x2="{W - 44}" y2="690" stroke="#E2DFD5" stroke-width="1"/>
  <g transform="translate(44, 706)">
    <rect x="0" y="0" width="14" height="10" rx="2.5" fill="#FFFFFF" stroke="#8FA5BD" stroke-width="1.2"/>
    <text x="22" y="9" font-size="10.8" class="sans-sub">Swin-Tiny &amp; Top-Down Pyramid</text>

    <rect x="234" y="0" width="14" height="10" rx="2.5" fill="#FBF3EF" stroke="#C86446" stroke-width="1.2"/>
    <text x="256" y="9" font-size="10.8" class="sans-sub">Adaptive Sim-BFF &amp; SCConv (Core Contributions)</text>

    <rect x="576" y="0" width="14" height="10" rx="2.5" fill="#E8F0EC" stroke="#3F7260" stroke-width="1.2"/>
    <text x="598" y="9" font-size="10.8" class="sans-sub">DySample &amp; Prototype Basis Masks</text>

    <text x="1352" y="9" text-anchor="end" font-size="9.8" class="mono-muted">Fig. 1 · SCProtoNet Framework</text>
  </g>
</svg>''')

    return "\n".join(parts)


def build_scrpg_svg() -> str:
    """Figure 2: SCRPG Module Anatomy in Anthropic/OpenAI/DeepMind editorial style."""
    W, H = 1360, 500

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif-title {{ font-family: "Georgia", "STIX Two Text", serif; font-weight: 400; fill: #141413; }}
      .sans-med {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 500; fill: #141413; }}
      .sans-semi {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #141413; }}
      .sans-sub {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #5E5D59; }}
      .eyebrow {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 600; letter-spacing: 1.2px; fill: #73716A; }}
      .mono {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 400; fill: #4A4945; }}
      .mono-muted {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 400; fill: #73716A; }}
      .math {{ font-family: "STIX Two Math", "STIX Two Text", Georgia, serif; font-style: italic; fill: #141413; }}
      .math-rm {{ font-family: "STIX Two Text", Georgia, serif; font-style: normal; }}
    </style>
    <marker id="arrInk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#4A4945"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#3B5B7C"/>
    </marker>
    <marker id="arrClay" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#C86446"/>
    </marker>
    <marker id="arrSage" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#3F7260"/>
    </marker>
  </defs>

  <!-- Warm Alabaster Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FAF9F5"/>

  <!-- Editorial Header -->
  <text x="44" y="42" font-size="10.2" class="eyebrow" fill="#9E4A31">MODULE ANATOMY  ·  SECTION III.A</text>
  <text x="44" y="72" font-size="22" class="serif-title">Spatial &amp; Channel Reconstruction Prototype Generation (SCRPG)</text>
  <line x1="44" y1="88" x2="{W - 44}" y2="88" stroke="#E2DFD5" stroke-width="1"/>

  <!-- Main Stage Surface -->
  <rect x="44" y="106" width="1272" height="332" rx="12" fill="#F3F1EA" stroke="#E2DFD5" stroke-width="1"/>

  <!-- Input Tensor -->
  <rect x="68" y="250" width="96" height="62" rx="8" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.2"/>
  <text x="116" y="276" text-anchor="middle" font-size="11.5" class="sans-semi">P2 Feature</text>
  <text x="116" y="294" text-anchor="middle" font-size="9.5" class="mono-muted">256×H×W</text>
  <line x1="164" y1="281" x2="192" y2="281" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>

  <!-- Proto1 -->
  <rect x="196" y="244" width="104" height="74" rx="8" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.25"/>
  <text x="248" y="272" text-anchor="middle" font-size="12" class="sans-semi">Proto1</text>
  <text x="248" y="290" text-anchor="middle" font-size="9.5" class="mono-muted">3× Conv3×3</text>
  <text x="248" y="304" text-anchor="middle" font-size="9.5" class="mono-muted">+ ReLU</text>

  <!-- Identity Residual Arch -->
  <path d="M 248 244 L 248 134 L 866 134 L 866 260" fill="none" stroke="#C86446" stroke-width="1.35" stroke-dasharray="4,3" marker-end="url(#arrClay)"/>
  <rect x="480" y="122" width="166" height="24" rx="12" fill="#FAF9F5" stroke="#DFAC9C" stroke-width="1"/>
  <text x="563" y="138" text-anchor="middle" font-size="10" class="sans-med" fill="#9E4A31">Identity Residual Skip</text>

  <line x1="300" y1="281" x2="330" y2="281" stroke="#3B5B7C" stroke-width="1.35" marker-end="url(#arrSlate)"/>

  <!-- ============ SRU PANEL (Slate Neutral) ============ -->
  <rect x="334" y="168" width="232" height="244" rx="10" fill="#EDF1F5" stroke="#B7C5D4" stroke-width="1.2"/>
  <text x="352" y="191" font-size="9.2" class="eyebrow" fill="#3B5B7C">STAGE A · SPATIAL (SRU)</text>

  <rect x="352" y="206" width="196" height="52" rx="7" fill="#FFFFFF" stroke="#8FA5BD" stroke-width="1.15"/>
  <text x="450" y="227" text-anchor="middle" font-size="11.5" class="sans-semi" fill="#1E3448">Spatial Separate</text>
  <text x="450" y="244" text-anchor="middle" font-size="9.3" class="sans-sub">GN Gate → Informative / Redundant</text>

  <line x1="412" y1="258" x2="412" y2="288" stroke="#3B5B7C" stroke-width="1.3" marker-end="url(#arrSlate)"/>
  <line x1="488" y1="258" x2="488" y2="288" stroke="#3B5B7C" stroke-width="1.3" marker-end="url(#arrSlate)"/>
  <text x="400" y="278" text-anchor="end" font-size="10" class="math" fill="#2D4F75">X<tspan dy="2" font-size="7.5" class="math-rm">1</tspan><tspan dx="-4" dy="-5.5" font-size="7.5">w</tspan></text>
  <text x="500" y="278" text-anchor="start" font-size="10" class="math" fill="#2D4F75">X<tspan dy="2" font-size="7.5" class="math-rm">2</tspan><tspan dx="-4" dy="-5.5" font-size="7.5">w</tspan></text>

  <rect x="352" y="292" width="196" height="52" rx="7" fill="#FFFFFF" stroke="#8FA5BD" stroke-width="1.15"/>
  <text x="450" y="313" text-anchor="middle" font-size="11.5" class="sans-semi" fill="#1E3448">Spatial Reconstruct</text>
  <text x="450" y="330" text-anchor="middle" font-size="9.3" class="sans-sub">Cross-Addition &amp; Concatenation</text>

  <rect x="360" y="366" width="180" height="28" rx="6" fill="#FAF9F5" stroke="#CFD9E3" stroke-width="1"/>
  <text x="450" y="384" text-anchor="middle" font-size="10.8" class="math" fill="#1E3448">
    F<tspan dy="2.5" font-size="7.8" class="math-rm">sp</tspan><tspan dy="-2.5"> = α·</tspan><tspan class="math-rm">Conv</tspan><tspan dy="2.5" font-size="7.5" class="math-rm">adapt</tspan><tspan dy="-2.5">(F) + β·F</tspan>
  </text>

  <line x1="566" y1="281" x2="594" y2="281" stroke="#C86446" stroke-width="1.35" marker-end="url(#arrClay)"/>

  <!-- ============ CRU PANEL (Warm Terracotta) ============ -->
  <rect x="598" y="168" width="234" height="244" rx="10" fill="#F7ECE7" stroke="#DFAC9C" stroke-width="1.2"/>
  <text x="616" y="191" font-size="9.2" class="eyebrow" fill="#9E4A31">STAGE B · CHANNEL (CRU)</text>

  <rect x="616" y="204" width="198" height="38" rx="7" fill="#FFFFFF" stroke="#D99882" stroke-width="1.15"/>
  <text x="715" y="220" text-anchor="middle" font-size="11" class="sans-semi" fill="#7D321C">Channel Split</text>
  <text x="715" y="234" text-anchor="middle" font-size="9.2" class="sans-sub">αC Upper (Rich) · (1−α)C Lower</text>

  <line x1="676" y1="242" x2="676" y2="258" stroke="#C86446" stroke-width="1.2" marker-end="url(#arrClay)"/>
  <line x1="754" y1="242" x2="754" y2="258" stroke="#C86446" stroke-width="1.2" marker-end="url(#arrClay)"/>

  <rect x="616" y="262" width="198" height="40" rx="7" fill="#FFFFFF" stroke="#D99882" stroke-width="1.15"/>
  <text x="715" y="279" text-anchor="middle" font-size="11" class="sans-semi" fill="#7D321C">Channel Transform</text>
  <text x="715" y="294" text-anchor="middle" font-size="9.1" class="sans-sub">GWC + PWC (Upper) | 1×1 PWC (Lower)</text>

  <line x1="676" y1="302" x2="676" y2="318" stroke="#C86446" stroke-width="1.2" marker-end="url(#arrClay)"/>
  <line x1="754" y1="302" x2="754" y2="318" stroke="#C86446" stroke-width="1.2" marker-end="url(#arrClay)"/>

  <rect x="616" y="322" width="198" height="36" rx="7" fill="#FFFFFF" stroke="#D99882" stroke-width="1.15"/>
  <text x="715" y="338" text-anchor="middle" font-size="11" class="sans-semi" fill="#7D321C">Channel Fuse</text>
  <text x="715" y="351" text-anchor="middle" font-size="9.1" class="sans-sub">GAP + Softmax Channel Attention</text>

  <rect x="622" y="370" width="186" height="28" rx="6" fill="#FAF9F5" stroke="#E5C4B8" stroke-width="1"/>
  <text x="715" y="388" text-anchor="middle" font-size="10.8" class="math" fill="#7D321C">
    F<tspan dy="2.5" font-size="7.8" class="math-rm">ch</tspan><tspan dy="-2.5"> = γ·σ(W</tspan><tspan dy="2.5" font-size="7.8">c</tspan><tspan dy="-2.5">·F</tspan><tspan dy="2.5" font-size="7.8" class="math-rm">sp</tspan><tspan dy="-2.5">) + δ·F</tspan><tspan dy="2.5" font-size="7.8" class="math-rm">sp</tspan>
  </text>

  <!-- Residual Sum -->
  <line x1="832" y1="281" x2="846" y2="281" stroke="#C86446" stroke-width="1.35" marker-end="url(#arrClay)"/>
  <circle cx="866" cy="281" r="16" fill="#FFFFFF" stroke="#C86446" stroke-width="1.4"/>
  <text x="866" y="286.5" text-anchor="middle" font-size="18" class="sans-semi" fill="#C86446">+</text>
  <line x1="882" y1="281" x2="906" y2="281" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>

  <!-- Proto2 -->
  <rect x="910" y="244" width="104" height="74" rx="8" fill="#FFFFFF" stroke="#CFCBC0" stroke-width="1.25"/>
  <text x="962" y="272" text-anchor="middle" font-size="12" class="sans-semi">Proto2</text>
  <text x="962" y="290" text-anchor="middle" font-size="9.5" class="mono-muted">Conv3×3+ReLU</text>
  <text x="962" y="304" text-anchor="middle" font-size="9.5" class="mono-muted">1×1 → k=32</text>

  <line x1="1014" y1="281" x2="1042" y2="281" stroke="#3F7260" stroke-width="1.35" marker-end="url(#arrSage)"/>

  <!-- ============ DYSAMPLE PANEL (Muted Sage) ============ -->
  <rect x="1046" y="186" width="154" height="196" rx="10" fill="#E8F0EC" stroke="#A6C4B6" stroke-width="1.2"/>
  <text x="1062" y="209" font-size="9.2" class="eyebrow" fill="#2F594A">STAGE C · DYSAMPLE</text>

  <rect x="1060" y="224" width="126" height="44" rx="7" fill="#FFFFFF" stroke="#8EB3A3" stroke-width="1.1"/>
  <text x="1123" y="243" text-anchor="middle" font-size="10.8" class="sans-semi" fill="#234539">Offset Generator</text>
  <text x="1123" y="258" text-anchor="middle" font-size="9" class="sans-sub">Scope-Aware ∇F</text>

  <line x1="1123" y1="268" x2="1123" y2="286" stroke="#3F7260" stroke-width="1.2" marker-end="url(#arrSage)"/>

  <rect x="1060" y="290" width="126" height="44" rx="7" fill="#FFFFFF" stroke="#8EB3A3" stroke-width="1.1"/>
  <text x="1123" y="309" text-anchor="middle" font-size="10.8" class="sans-semi" fill="#234539">Point Sampling</text>
  <text x="1123" y="324" text-anchor="middle" font-size="9" class="mono-muted">grid_sample (×2)</text>

  <text x="1123" y="363" text-anchor="middle" font-size="9.8" class="math" fill="#234539">
    M = σ(W<tspan dy="2" font-size="7">s</tspan><tspan dy="-2">·</tspan><tspan class="math-rm">DySample</tspan>(F))
  </text>

  <line x1="1200" y1="281" x2="1220" y2="281" stroke="#4A4945" stroke-width="1.35" marker-end="url(#arrInk)"/>

  <!-- Output Tensor -->
  <rect x="1224" y="246" width="72" height="70" rx="8" fill="#1D2C3D"/>
  <text x="1260" y="272" text-anchor="middle" font-size="11" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FAF9F5">Proto</text>
  <text x="1260" y="287" text-anchor="middle" font-size="11" font-weight="600" font-family="Helvetica Neue, Arial, sans-serif" fill="#FAF9F5">Masks</text>
  <text x="1260" y="305" text-anchor="middle" font-size="8.6" font-family="Menlo, monospace" fill="#B7C5D4">32×2H×2W</text>

  <!-- Editorial Footer -->
  <line x1="44" y1="458" x2="{W - 44}" y2="458" stroke="#E2DFD5" stroke-width="1"/>
  <text x="44" y="479" font-size="10.8" class="sans-sub">SRU and CRU sequentially suppress spatial and channel redundancy with an identity skip, while DySample allocates denser sampling along object boundaries.</text>
  <text x="{W - 44}" y="479" text-anchor="end" font-size="9.8" class="mono-muted">Fig. 2 · SCRPG Module</text>
</svg>'''


def build_tradeoff_svg() -> str:
    """Figure 3: COCO Speed vs. Mask AP Trade-off in Anthropic / OpenAI Research Blog style."""
    W, H = 880, 520
    px0, py0, px1, py1 = 84, 108, 826, 434
    pw, ph = px1 - px0, py1 - py0

    x_min, x_max = 5.0, 40.0
    y_min, y_max = 26.0, 43.0

    def sx(x: float) -> float:
        return px0 + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return py1 - (y - y_min) / (y_max - y_min) * ph

    models = [
        ("Max-DeepLab", 10.5, 40.3, "#6F767E", "square", (14, -4, "start")),
        ("MaskFormer", 11.4, 37.5, "#6F767E", "square", (18, -8, "start")),
        ("BlendMask", 18.6, 31.6, "#3B6EA5", "circle", (0, -24, "middle")),
        ("CondInst", 27.8, 31.6, "#3F7260", "circle", (-14, 24, "end")),
        ("YOLACT", 33.5, 29.8, "#8C7853", "circle", (0, 26, "middle")),
        ("SCProtoNet (Ours)", 35.2, 32.3, "#C86446", "ours", (0, -34, "middle")),
    ]

    # Ultra-subtle horizontal hairlines only (Anthropic / Economist / OpenAI chart grammar)
    grid = []
    for yv in [26, 28, 30, 32, 34, 36, 38, 40, 42]:
        gy = sy(yv)
        grid.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px1}" y2="{gy:.1f}" stroke="#E6E3DA" stroke-width="0.9"/>')
        grid.append(f'<text x="{px0 - 12}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" class="mono-muted">{yv}</text>')
    for xv in range(5, 45, 5):
        gx = sx(xv)
        grid.append(f'<line x1="{gx:.1f}" y1="{py1}" x2="{gx:.1f}" y2="{py1 + 5}" stroke="#8C8A82" stroke-width="1"/>')
        grid.append(f'<text x="{gx:.1f}" y="{py1 + 22}" text-anchor="middle" font-size="11" class="mono-muted">{xv}</text>')

    rt_x = sx(30.0)
    p_path = f"M {sx(10.5):.1f} {sy(40.3):.1f} C {sx(11.0):.1f} {sy(35.8):.1f}, {sx(21.5):.1f} {sy(33.2):.1f}, {sx(35.2):.1f} {sy(32.3):.1f}"

    markers = []
    for name, fps, ap, color, shape, (dx, dy, anchor) in models:
        mx, my = sx(fps), sy(ap)
        if shape == "square":
            markers.append(
                f'<rect x="{mx - 5.5:.1f}" y="{my - 5.5:.1f}" width="11" height="11" rx="2" fill="{color}" stroke="#FAF9F5" stroke-width="1.5"/>'
            )
        elif shape == "circle":
            markers.append(
                f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="6" fill="{color}" stroke="#FAF9F5" stroke-width="1.6"/>'
            )
        elif shape == "ours":
            # Signature Anthropic-style concentric terracotta beacon
            markers.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="18" fill="#C86446" fill-opacity="0.14"/>')
            markers.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="11" fill="#C86446" fill-opacity="0.24"/>')
            markers.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="6.8" fill="#C86446" stroke="#FAF9F5" stroke-width="1.8"/>')

        is_ours = shape == "ours"
        f_col = "#9E4A31" if is_ours else "#141413"
        cls_name = "sans-semi" if is_ours else "sans-med"
        markers.append(
            f'<text x="{mx + dx:.1f}" y="{my + dy:.1f}" text-anchor="{anchor}" font-size="12" class="{cls_name}" fill="{f_col}">{name}</text>'
        )
        sub_txt = f"{ap:.1f} AP · {fps:.1f} FPS"
        sub_col = "#B24E32" if is_ours else "#73716A"
        markers.append(
            f'<text x="{mx + dx:.1f}" y="{my + dy + 14:.1f}" text-anchor="{anchor}" font-size="9.8" class="mono-muted" fill="{sub_col}">{sub_txt}</text>'
        )

    yx, yy = sx(33.5), sy(29.8)
    ox, oy = sx(35.2), sy(32.3)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif-title {{ font-family: "Georgia", "STIX Two Text", serif; font-weight: 400; fill: #141413; }}
      .sans-med {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 500; fill: #141413; }}
      .sans-semi {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 600; fill: #141413; }}
      .sans-sub {{ font-family: "Helvetica Neue", Arial, sans-serif; font-weight: 400; fill: #5E5D59; }}
      .eyebrow {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 600; letter-spacing: 1.2px; fill: #73716A; }}
      .mono-muted {{ font-family: "Menlo", "SF Mono", monospace; font-weight: 400; fill: #73716A; }}
    </style>
    <marker id="arrClay" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 1.5 2 L 8.5 5 L 1.5 8 z" fill="#C86446"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FAF9F5"/>

  <!-- Editorial Header -->
  <text x="52" y="38" font-size="9.8" class="eyebrow" fill="#9E4A31">BENCHMARK · COCO VAL2017</text>
  <text x="52" y="66" font-size="21" class="serif-title">Speed–Accuracy Frontier for Real-Time Instance Segmentation</text>
  <text x="52" y="88" font-size="11.8" class="sans-sub">Mask AP (%) vs. inference throughput (FPS) measured on a single NVIDIA RTX 3090 GPU.</text>

  <!-- Real-time Zone (>= 30 FPS) -->
  <rect x="{rt_x:.1f}" y="{py0}" width="{px1 - rt_x:.1f}" height="{ph}" fill="#E8F0EC" fill-opacity="0.58"/>
  <line x1="{rt_x:.1f}" y1="{py0}" x2="{rt_x:.1f}" y2="{py1}" stroke="#6E9E8B" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="{rt_x + 14:.1f}" y="{py0 + 44}" font-size="9.5" class="eyebrow" fill="#2F594A">REAL-TIME THRESHOLD ≥ 30 FPS</text>

  <!-- Minimalist Grid -->
  {"".join(grid)}

  <!-- Pareto Envelope -->
  <path d="{p_path}" fill="none" stroke="#B7B3A8" stroke-width="1.25" stroke-dasharray="4,4"/>

  <!-- Gain vector YOLACT -> SCProtoNet -->
  <line x1="{yx + 3:.1f}" y1="{yy - 7:.1f}" x2="{ox - 5:.1f}" y2="{oy + 11:.1f}" stroke="#C86446" stroke-width="1.35" stroke-dasharray="3,2" marker-end="url(#arrClay)"/>
  <text x="{(yx + ox)/2 + 12:.1f}" y="{(yy + oy)/2 + 6:.1f}" font-size="10" class="mono-muted" fill="#B24E32">+2.5 AP</text>

  <!-- Bottom Baseline Only -->
  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#141413" stroke-width="1.2"/>

  <!-- Axis Labels -->
  <text x="{(px0 + px1)/2:.1f}" y="{py1 + 48}" text-anchor="middle" font-size="11.5" class="sans-med" fill="#4A4945">Inference Speed (FPS, NVIDIA RTX 3090)</text>
  <text x="32" y="{(py0 + py1)/2:.1f}" text-anchor="middle" font-size="11.5" class="sans-med" fill="#4A4945" transform="rotate(-90 32 {(py0 + py1)/2:.1f})">COCO Mask AP (%)</text>

  <!-- Data Points -->
  {"".join(markers)}

  <!-- Footer -->
  <text x="52" y="502" font-size="9.6" class="mono-muted">Source: SCProtoNet (IJCNN 2025), Table I · Higher &amp; further right is better.</text>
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
