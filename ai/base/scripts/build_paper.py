"""Populate docs/paper_template.md strictly from ai/base/results/ JSON and PNG files."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("ai/base/results")
TEMPLATE_PATH = Path("docs/paper_template.md")
OUTPUT_PATH = Path("docs/paper_filled.md")
IEEE_TEMPLATE_PATH = Path("docs/paper_ieee_template.tex")
IEEE_OUTPUT_PATH = Path("docs/paper_ieee.tex")
FIGURES_DIR = Path("docs/figures")
COPY_FIGURES = (
    "salinas_split.png",
    "cloud_robustness.png",
    "reliability_diagram.png",
    "conformal_coverage.png",
    "attribution_overlay.png",
    "change_triptych.png",
)
CALIBRATION_KEYS = {
    ("gate3c.json", "temperature"),
    ("gate3c.json", "ece_before"),
    ("gate3c.json", "ece_after"),
}

PLACEHOLDER_RE = re.compile(r"\{\{([^:{}]+):([^{}]+)\}\}")


def _resolve_key_path(obj: Any, key_path: str) -> tuple[bool, Any]:
    cur = obj
    for part in key_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return False, None
        else:
            return False, None
    return True, cur


def _format_value(val: Any) -> str:
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _fill_template(
    template_path: Path,
    output_path: Path,
    cache: dict[str, Any],
    missing: list[str],
) -> None:
    template = template_path.read_text(encoding="utf-8")

    def replace(match: re.Match[str]) -> str:
        filename = match.group(1).strip()
        key_path = match.group(2).strip()
        if filename not in cache:
            p = RESULTS_DIR / filename
            if p.is_file():
                cache[filename] = json.loads(p.read_text(encoding="utf-8"))
            else:
                cache[filename] = None

        data = cache[filename]
        if data is None:
            if (filename, key_path) in CALIBRATION_KEYS:
                return "calibration pending"
            missing.append(f"{filename}:{key_path}")
            return "[DATA]"

        found, val = _resolve_key_path(data, key_path)
        if not found:
            if (filename, key_path) in CALIBRATION_KEYS:
                return "calibration pending"
            missing.append(f"{filename}:{key_path}")
            return "[DATA]"

        return _format_value(val)

    filled = PLACEHOLDER_RE.sub(replace, template)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(filled, encoding="utf-8")


def main() -> int:
    cache: dict[str, Any] = {}
    missing: list[str] = []

    _fill_template(TEMPLATE_PATH, OUTPUT_PATH, cache, missing)
    if IEEE_TEMPLATE_PATH.is_file():
        _fill_template(IEEE_TEMPLATE_PATH, IEEE_OUTPUT_PATH, cache, missing)

    # Copy saved PNG figures only (never re-run training).
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for fname in COPY_FIGURES:
        src = RESULTS_DIR / fname
        if src.is_file():
            shutil.copy2(src, FIGURES_DIR / fname)
            copied.append(fname)
        else:
            missing.append(f"figure:{fname}")

    print(f"Wrote {OUTPUT_PATH}, {IEEE_OUTPUT_PATH}, and copied {len(copied)} figures to {FIGURES_DIR}")
    if missing:
        print("MISSING KEYS/FIGURES:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
