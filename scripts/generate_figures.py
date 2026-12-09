"""Generate crisp, zero-dependency publication-grade SVG figures from docs/data/*.json.

Re-run this script after any data refresh (e.g. final snapshot sync) to update all README figures.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT = "system-ui, -apple-system, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_fig1_bpmon1():
    bm = json.loads((DATA / "bpmon1_curve.json").read_text(encoding="utf-8"))
    tr = json.loads((DATA / "training_curve.json").read_text(encoding="utf-8"))
    snaps = bm["snapshots"]
    tpts = tr["points"]
    best = bm["best"]
    latest = bm["latest"]

    W, H = 980, 440
    pl, pr, pt, pb = 68, 36, 62, 58
    pw, ph = W - pl - pr, H - pt - pb

    max_v = max(snaps[-1]["v"], tpts[-1]["v"], 16200)
    def sx(v): return pl + (v / max_v) * pw
    def sy(y): return pt + (1.0 - y / 100.0) * ph

    # Phase bands
    bands = [
        (0, 9452, "#f3f6f8", "Phase 1: Two-Brain Baseline"),
        (9452, 10862, "#f8f5ef", "80% Plateau"),
        (10862, 15490, "#ebf5f5", "Phase 2: Breaking the 80% Ceiling"),
        (15490, max_v, "#fdf3ed", "Phase 3"),
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="12"/>',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" fill="none" stroke="#dbe2e5" rx="12"/>',
        f'<text x="{pl}" y="28" font-family="{FONT}" font-size="16" font-weight="750" fill="#1d2d3a">BiPolicy Ironclad A10 — 2,000-Seed Fixed Benchmark (Zero-Search Direct Play)</text>',
        f'<text x="{pl}" y="47" font-family="{FONT}" font-size="12" fill="#5d6e7a">{len(snaps)} full 2,000-seed tests · {bm["exported_decisions"]/1e9:.2f}B decisions · Peak {best["wr"]:.2f}% ({best["wins"]}/2,000) · Latest {latest["wr"]:.2f}%</text>',
    ]
    for v0, v1, col, lbl in bands:
        x0, x1 = sx(v0), sx(v1)
        svg.append(f'<rect x="{x0:.1f}" y="{pt}" width="{max(0, x1-x0):.1f}" height="{ph}" fill="{col}"/>')
        if x1 - x0 > 55:
            svg.append(f'<text x="{(x0+x1)/2:.1f}" y="{pt+16}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="650" fill="#5d6e7a">{esc(lbl)}</text>')

    # Horizontal gridlines
    for yv in (0, 20, 40, 60, 70, 80, 90, 100):
        yy = sy(yv)
        dash = ' stroke-dasharray="3,4"' if yv not in (0, 80) else ""
        col = "#b8c7ce" if yv == 80 else "#e2e8ec"
        svg.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{W-pr}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{pl-10}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="#5d6e7a">{yv}%</text>')

    # Vertical ticks
    for xv in range(0, int(max_v) + 1, 2000):
        xx = sx(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{pt+ph}" x2="{xx:.1f}" y2="{pt+ph+5}" stroke="#9db0ba"/>')
        dec_b = (xv / max_v) * (bm["exported_decisions"] / 1e9)
        lbl_x = "0" if xv == 0 else f"{dec_b:.1f}B"
        svg.append(f'<text x="{xx:.1f}" y="{pt+ph+20}" text-anchor="middle" font-family="{MONO}" font-size="11" fill="#5d6e7a">{lbl_x}</text>')
    svg.append(f'<text x="{pl+pw/2:.1f}" y="{H-12}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#465966">Training Progress (0 → {bm["exported_decisions"]/1e9:.2f} Billion Self-Play Decisions)</text>')

    # Phase dividers
    for dv in (10862, 15490):
        xx = sx(dv)
        svg.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ph}" stroke="#b55436" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>')

    # Online training sampled win rate curve
    tr_poly = " ".join(f"{sx(p['v']):.1f},{sy(p['run_win']*100):.1f}" for p in tpts if "run_win" in p)
    svg.append(f'<polyline fill="none" stroke="#8aa8b0" stroke-width="1.8" opacity="0.85" points="{tr_poly}"/>')

    # Act 3 conditional survival curve (from v2500+)
    a3_poly = " ".join(f"{sx(s['v']):.1f},{sy(s['a3_cond']):.1f}" for s in snaps if s["v"] >= 2500)
    svg.append(f'<polyline fill="none" stroke="#c88a2b" stroke-width="1.8" stroke-dasharray="5,3" opacity="0.85" points="{a3_poly}"/>')

    # Main BPMON1 EMA Greedy curve + subtle area fill
    bm_pts = [(sx(s["v"]), sy(s["wr"])) for s in snaps]
    bm_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in bm_pts)
    area_pts = f"{bm_pts[0][0]:.1f},{sy(0):.1f} " + bm_poly + f" {bm_pts[-1][0]:.1f},{sy(0):.1f}"
    svg.append(f'<polygon points="{area_pts}" fill="#21737a" opacity="0.08"/>')
    svg.append(f'<polyline fill="none" stroke="#21737a" stroke-width="2.8" points="{bm_poly}"/>')

    # Dots on snapshots >= v9452
    for s in snaps:
        if s["v"] >= 9452:
            r = 4.2 if s["v"] in (best["v"], 10861, latest["v"]) else 2.4
            col = "#b55436" if s["v"] == best["v"] else "#21737a"
            svg.append(f'<circle cx="{sx(s["v"]):.1f}" cy="{sy(s["wr"]):.1f}" r="{r}" fill="{col}" stroke="#fff" stroke-width="1"/>')

    # Milestone callouts
    def callout(v, wr, text, dx, dy, color="#1d2d3a"):
        x, y = sx(v), sy(wr)
        tx, ty = x + dx, y + dy
        svg.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{color}" stroke-width="1" opacity="0.7"/>')
        svg.append(f'<rect x="{tx-4:.1f}" y="{ty-13:.1f}" width="{len(text)*6.5+10:.0f}" height="18" rx="4" fill="#fff" stroke="{color}" stroke-width="0.9"/>')
        svg.append(f'<text x="{tx+1:.1f}" y="{ty:.1f}" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{color}">{esc(text)}</text>')

    callout(10861, 80.15, "Plateau: 80.15%", -145, 24, "#5d6e7a")
    callout(best["v"], best["wr"], f"Peak: {best['wr']:.2f}%", -105, -24, "#b55436")
    if latest["v"] != best["v"]:
        callout(latest["v"], latest["wr"], f"Latest: {latest['wr']:.2f}%", -115, 30, "#21737a")

    # Legend
    ly = pt + ph - 48
    lx = pl + 16
    svg.append(f'<rect x="{lx}" y="{ly}" width="372" height="40" rx="7" fill="#ffffff" fill-opacity="0.92" stroke="#dbe2e5"/>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+14}" x2="{lx+34}" y2="{ly+14}" stroke="#21737a" stroke-width="2.8"/>')
    svg.append(f'<text x="{lx+40}" y="{ly+18}" font-family="{FONT}" font-size="11" font-weight="650" fill="#1d2d3a">2,000-Seed Benchmark (Zero Search)</text>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+30}" x2="{lx+34}" y2="{ly+30}" stroke="#c88a2b" stroke-width="1.8" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{lx+40}" y="{ly+34}" font-family="{FONT}" font-size="11" fill="#5d6e7a">Act 3 Survival (given entry)</text>')
    svg.append(f'<line x1="{lx+205}" y1="{ly+30}" x2="{lx+227}" y2="{ly+30}" stroke="#8aa8b0" stroke-width="1.8"/>')
    svg.append(f'<text x="{lx+233}" y="{ly+34}" font-family="{FONT}" font-size="11" fill="#5d6e7a">Training WR (w/ explore)</text>')

    svg.append("</svg>")
    (ASSETS / "fig1_bpmon1_trajectory.svg").write_text("\n".join(svg), encoding="utf-8")


def make_fig2_anatomy():
    bm = json.loads((DATA / "bpmon1_curve.json").read_text(encoding="utf-8"))
    cf = json.loads((DATA / "counterfactuals.json").read_text(encoding="utf-8"))
    snaps = [s for s in bm["snapshots"] if s["v"] >= 9452]
    best = bm["best"]

    W, H = 980, 390
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="12"/>',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" fill="none" stroke="#dbe2e5" rx="12"/>',
    ]

    # LEFT PANEL: Act 3 Double-Boss Deaths Collapse
    lx0, ly0, lw, lh = 56, 62, 430, 265
    svg.append(f'<text x="{lx0}" y="28" font-family="{FONT}" font-size="15" font-weight="750" fill="#1d2d3a">A. Act 3 Double-Boss Deaths Dropped by Half</text>')
    svg.append(f'<text x="{lx0}" y="46" font-family="{FONT}" font-size="11.5" fill="#5d6e7a">Deaths per 2,000 runs: Boss 1 (46 → 16) &amp; Boss 2 (193 → 93)</text>')

    min_v, max_v = snaps[0]["v"], snaps[-1]["v"]
    def sx(v): return lx0 + (v - min_v) / max(1, max_v - min_v) * lw
    def sy(d): return ly0 + (1.0 - d / 260.0) * lh

    # Phase 2 shading
    x_c = sx(10862)
    svg.append(f'<rect x="{x_c:.1f}" y="{ly0}" width="{lx0+lw-x_c:.1f}" height="{lh}" fill="#ebf5f5"/>')
    svg.append(f'<line x1="{x_c:.1f}" y1="{ly0}" x2="{x_c:.1f}" y2="{ly0+lh}" stroke="#b55436" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{x_c+6:.1f}" y="{ly0+15}" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#b55436">Chained Act 3 Bosses + Reward Shift</text>')

    for yv in (0, 50, 100, 150, 200, 250):
        yy = sy(yv)
        svg.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" stroke="#e4eaed"/>')
        svg.append(f'<text x="{lx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="#5d6e7a">{yv}</text>')

    b2_poly = " ".join(f"{sx(s['v']):.1f},{sy(s['a3_b2']):.1f}" for s in snaps)
    b1_poly = " ".join(f"{sx(s['v']):.1f},{sy(s['a3_b1']):.1f}" for s in snaps)
    e1_poly = " ".join(f"{sx(s['v']):.1f},{sy(s['a1_e']):.1f}" for s in snaps)
    svg.append(f'<polyline fill="none" stroke="#b55436" stroke-width="2.6" points="{b2_poly}"/>')
    svg.append(f'<polyline fill="none" stroke="#21737a" stroke-width="2.2" points="{b1_poly}"/>')
    svg.append(f'<polyline fill="none" stroke="#c88a2b" stroke-width="1.8" stroke-dasharray="4,3" points="{e1_poly}"/>')

    for xv in (10000, 12000, 14000, 15800):
        if min_v <= xv <= max_v:
            svg.append(f'<text x="{sx(xv):.1f}" y="{ly0+lh+18}" text-anchor="middle" font-family="{MONO}" font-size="10.5" fill="#5d6e7a">v{xv//1000}.{xv%1000//100}k</text>')

    # Legend left
    svg.append(f'<line x1="{lx0}" y1="{H-20}" x2="{lx0+18}" y2="{H-20}" stroke="#b55436" stroke-width="2.6"/>')
    svg.append(f'<text x="{lx0+23}" y="{H-16}" font-family="{FONT}" font-size="11" fill="#1d2d3a">Act 3 Boss 2</text>')
    svg.append(f'<line x1="{lx0+115}" y1="{H-20}" x2="{lx0+133}" y2="{H-20}" stroke="#21737a" stroke-width="2.2"/>')
    svg.append(f'<text x="{lx0+138}" y="{H-16}" font-family="{FONT}" font-size="11" fill="#1d2d3a">Act 3 Boss 1</text>')
    svg.append(f'<line x1="{lx0+230}" y1="{H-20}" x2="{lx0+248}" y2="{H-20}" stroke="#c88a2b" stroke-width="1.8" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{lx0+253}" y="{H-16}" font-family="{FONT}" font-size="11" fill="#1d2d3a">Act 1 Elite (persistent)</text>')

    # RIGHT PANEL: Replaying Lost Fights 8x Each
    rx0, ry0, rw = 540, 62, 410
    svg.append(f'<text x="{rx0}" y="28" font-family="{FONT}" font-size="15" font-weight="750" fill="#1d2d3a">B. Replaying Lost Fights 8× Each (80% Plateau)</text>')
    svg.append(f'<text x="{rx0}" y="46" font-family="{FONT}" font-size="11.5" fill="#5d6e7a">Act 1 losses were ~76% winnable; Act 3 lost 11.9% in Boss 1</text>')

    bars = [
        ("Act 1 Boss Losses (64 fights × 8)", 76.4, "Only 3.1% unwinnable (0/8)", "#267048"),
        ("Act 1 Elite Losses (37 fights × 8)", 76.0, "Only 2.7% unwinnable (0/8)", "#267048"),
        ("Act 3 Boss 1 → Boss 2 Chain (40 × 8)", 56.9, "12.5% unwinnable (0/8)", "#21737a"),
        ("Act 3 Boss 2 Entry Only (40 × 8)", 45.0, "27.5% unwinnable (-11.9pp)", "#b55436"),
    ]
    for idx, (label, val, note, col) in enumerate(bars):
        by = ry0 + 18 + idx * 64
        svg.append(f'<text x="{rx0}" y="{by}" font-family="{FONT}" font-size="12" font-weight="700" fill="#1d2d3a">{esc(label)}</text>')
        svg.append(f'<text x="{rx0+rw}" y="{by}" text-anchor="end" font-family="{MONO}" font-size="12" font-weight="700" fill="{col}">{val:.1f}%</text>')
        svg.append(f'<rect x="{rx0}" y="{by+8}" width="{rw}" height="24" rx="5" fill="#edf2f4"/>')
        bw = rw * (val / 100.0)
        svg.append(f'<rect x="{rx0}" y="{by+8}" width="{bw:.1f}" height="24" rx="5" fill="{col}"/>')
        svg.append(f'<text x="{rx0+8}" y="{by+24}" font-family="{FONT}" font-size="11" font-weight="650" fill="#ffffff">{esc(note)}</text>')

    svg.append("</svg>")
    (ASSETS / "fig2_act_deaths_and_rerolls.svg").write_text("\n".join(svg), encoding="utf-8")


def make_fig3_architecture():
    W, H = 980, 410
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="12"/>',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" fill="none" stroke="#dbe2e5" rx="12"/>',
        f'<text x="32" y="30" font-family="{FONT}" font-size="16" font-weight="750" fill="#1d2d3a">Two-Brain Architecture — Separate Combat &amp; Deckbuilding Networks</text>',
        f'<text x="32" y="49" font-family="{FONT}" font-size="12" fill="#5d6e7a">Entity-Level Game State · Two Specialized 6-Layer Transformers · Decoupled Self-Play RL (Zero Tree Search)</text>',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#4f6673"/></marker></defs>',
    ]

    def box(x, y, w, h, title, lines, fill="#f6f9fa", stroke="#9cb5be", title_col="#1d2d3a"):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        svg.append(f'<text x="{x+12}" y="{y+22}" font-family="{FONT}" font-size="12.5" font-weight="750" fill="{title_col}">{esc(title)}</text>')
        for i, ln in enumerate(lines):
            svg.append(f'<text x="{x+12}" y="{y+40+i*16}" font-family="{FONT}" font-size="11" fill="#465966">{esc(ln)}</text>')

    # Env + Obs
    box(28, 130, 178, 150, "StS2 Game State", [
        "Ironclad Ascension 10",
        "Entity-level view of:",
        "• Cards, Enemies, Potions",
        "• Relics, Map, Shop, Events",
        "Full Runs + Targeted",
        "Combat Practice Mode",
    ], "#f2f6f8", "#6d8894")

    # Router
    box(236, 165, 118, 82, "Decision Router", [
        "In Combat?",
        "→ Combat Brain",
        "Else → Deck Brain",
    ], "#fdf6e7", "#c48426", "#8c550d")

    # Combat branch (top)
    box(390, 74, 245, 132, "Combat Brain (Tactics)", [
        "6-Layer Transformer (d=256)",
        "Card play, targeting & potions",
        "Sees hand, enemies & intents",
        "Predicts win/survival value",
        "Trains on Act 3 Boss 1→2",
        "as one continuous battle",
    ], "#eaf4f4", "#21737a", "#175459")

    # Planner branch (bottom)
    box(390, 228, 245, 140, "Deckbuilding Brain (Strategy)", [
        "6-Layer Transformer (d=256)",
        "Card drafting, map, shop, events",
        "Sees offered cards & full map",
        "Summary slots for deck & relics",
        "Forced exploration floor (6%)",
        "3-card Exhaust synergy packs",
    ], "#fcf3ee", "#b55436", "#8f3c22")

    # Learner / Objective
    box(675, 86, 276, 268, "Decoupled Self-Play Trainer", [
        "Each brain trains with its own",
        "value head, temperature & schedule",
        "",
        "Key Breakthroughs:",
        "• Chain Act 3 Boss 1 & Boss 2",
        "• Move Boss 1 reward (+1.5) to",
        "  final victory (+5.5, total 7.08)",
        "• Boost Act 1 Elite practice share",
        "",
        "6× RTX 4090D Engineering:",
        "• Muon + AdamW · EMA weights",
        "• 30 GPU + 8 CPU actors",
        "• 5,328 decisions/sec (+43.6%)",
    ], "#f6f8fa", "#2d4454", "#1d2d3a")

    # Arrows
    arrows = [
        (206, 205, 234, 205),
        (354, 190, 388, 145),
        (354, 222, 388, 285),
        (635, 140, 673, 165),
        (635, 295, 673, 265),
    ]
    for x1, y1, x2, y2 in arrows:
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#4f6673" stroke-width="1.8" marker-end="url(#arr)"/>')

    svg.append("</svg>")
    (ASSETS / "fig3_bipolicy_architecture.svg").write_text("\n".join(svg), encoding="utf-8")


def make_fig4_infra_and_cards():
    cf = json.loads((DATA / "counterfactuals.json").read_text(encoding="utf-8"))
    gc = json.loads((DATA / "greedy_cards.json").read_text(encoding="utf-8"))
    latest = gc["latest"] or gc["peak"]
    cmap = {c["key"]: c for c in latest["cards"]}

    W, H = 980, 390
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff" rx="12"/>',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" fill="none" stroke="#dbe2e5" rx="12"/>',
    ]

    # LEFT: Infra throughput progression
    lx0, ly0, lw = 32, 66, 430
    svg.append(f'<text x="{lx0}" y="28" font-family="{FONT}" font-size="15" font-weight="750" fill="#1d2d3a">A. Training Speedup on 6× RTX 4090D</text>')
    svg.append(f'<text x="{lx0}" y="46" font-family="{FONT}" font-size="11.5" fill="#5d6e7a">Throughput from 3,710 → 5,328 decisions/sec (+43.6%)</text>')

    infra_labels = [
        "Initial Baseline (30 GPU workers)",
        "Encoder Reuse + Transfer Overlap",
        "Hybrid 30 GPU + 8 Pinned CPU Workers",
        "Temporary Queue-Backpressure Dip",
        "Feature Cache + 1ms Handoff (Final)",
    ]
    infra = cf["infra_progression"]
    cols = ["#7d919b", "#2d838a", "#21737a", "#b55436", "#267048"]
    for i, item in enumerate(infra):
        by = ly0 + i * 58
        lbl = infra_labels[i] if i < len(infra_labels) else item["stage"]
        dps = item["dps"]
        svg.append(f'<text x="{lx0}" y="{by+12}" font-family="{FONT}" font-size="11.5" font-weight="650" fill="#1d2d3a">{esc(lbl)}</text>')
        svg.append(f'<text x="{lx0+lw}" y="{by+12}" text-anchor="end" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{cols[i]}">{dps:,} dec/s ({item["update_s"]}s)</text>')
        svg.append(f'<rect x="{lx0}" y="{by+19}" width="{lw}" height="20" rx="4" fill="#edf2f4"/>')
        bw = lw * (dps / 5800.0)
        svg.append(f'<rect x="{lx0}" y="{by+19}" width="{bw:.1f}" height="20" rx="4" fill="{cols[i]}"/>')

    # RIGHT: Act-sensitive drafting (Act 1 -> Act 2 -> Act 3)
    rx0, ry0, rw = 515, 66, 430
    svg.append(f'<text x="{rx0}" y="28" font-family="{FONT}" font-size="15" font-weight="750" fill="#1d2d3a">B. How an 86% AI Drafts Across Acts</text>')
    svg.append(f'<text x="{rx0}" y="46" font-family="{FONT}" font-size="11.5" fill="#5d6e7a">Act 1 Frontload (top) vs. Act 2–3 Scaling Engines (bottom)</text>')

    showcase = [
        ("UNRELENTING", "#b55436"),
        ("ANGER", "#b55436"),
        ("BULLY", "#b55436"),
        ("FEEL_NO_PAIN", "#21737a"),
        ("BURNING_PACT", "#21737a"),
        ("CRUELTY", "#21737a"),
        ("BARRICADE", "#21737a"),
    ]
    for i, (ck, col) in enumerate(showcase):
        c = cmap.get(ck)
        if not c:
            continue
        by = ry0 + i * 42
        svg.append(f'<text x="{rx0}" y="{by+14}" font-family="{MONO}" font-size="11" font-weight="700" fill="#1d2d3a">{ck}</text>')
        # Three mini bars for A1 / A2 / A3
        bx = rx0 + 118
        seg_w = 95
        for ai, (aname, aval, op) in enumerate((("A1", c["a1"], "0.55"), ("A2", c["a2"], "0.78"), ("A3", c["a3"], "1.0"))):
            sx_ = bx + ai * (seg_w + 8)
            svg.append(f'<rect x="{sx_}" y="{by+3}" width="{seg_w}" height="16" rx="3" fill="#edf2f4"/>')
            fw = seg_w * min(1.0, aval / 100.0)
            svg.append(f'<rect x="{sx_}" y="{by+3}" width="{fw:.1f}" height="16" rx="3" fill="{col}" opacity="{op}"/>')
            svg.append(f'<text x="{sx_+seg_w-3}" y="{by+15}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="#1d2d3a">{aname}:{aval:.0f}%</text>')

    svg.append(f'<text x="{rx0}" y="{H-16}" font-family="{FONT}" font-size="11" fill="#5d6e7a">Red: Act 1 Frontload (pick early, skip late) · Teal: Act 2–3 Engines (skip Act 1, draft late)</text>')
    svg.append("</svg>")
    (ASSETS / "fig4_infra_and_greedy_cards.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    make_fig1_bpmon1()
    make_fig2_anatomy()
    make_fig3_architecture()
    make_fig4_infra_and_cards()
    print("Generated 4 publication SVG figures in", ASSETS)
