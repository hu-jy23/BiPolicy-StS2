"""Refresh docs/assets/data_bundle.js and all static SVG figures from docs/data/*.json.

Usage:
    python3 scripts/build_site_data.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

bundle = {
    "bpmon1": json.loads((DATA / "bpmon1_curve.json").read_text(encoding="utf-8")),
    "training": json.loads((DATA / "training_curve.json").read_text(encoding="utf-8")),
    "greedy": json.loads((DATA / "greedy_cards.json").read_text(encoding="utf-8")),
    "counterfactuals": json.loads((DATA / "counterfactuals.json").read_text(encoding="utf-8")),
}

out_js = ASSETS / "data_bundle.js"
out_js.write_text(
    "// Auto-generated from docs/data/*.json by scripts/build_site_data.py\n"
    "window.BIPOLICY_DATA = " + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n",
    encoding="utf-8",
)
print(f"Wrote {out_js} ({out_js.stat().st_size:,} B)")

subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_figures.py")], check=True)
