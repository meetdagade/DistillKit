"""Package DistillKit.zip + known_exploited_vulnerabilities.csv into kaggle_export/distillkit-bundle.zip."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kaggle_export"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INNER_ZIP = OUT_DIR / "DistillKit.zip"
BUNDLE_ZIP = OUT_DIR / "distillkit-bundle.zip"
CISA_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.csv"

EXCLUDE_PREFIXES = (
    ".venv",
    ".git",
    ".distillkit",
    "generated_datasets",
    "kaggle_export",
    "__pycache__",
    ".pytest_cache",
    "distillkit.egg-info",
)


def _should_exclude(rel: Path) -> bool:
    parts = rel.parts
    for part in parts:
        if any(part == p or part.startswith(p) for p in EXCLUDE_PREFIXES):
            return True
    if rel.name == "DistillKit.zip" or rel.name.endswith(".pyc"):
        return True
    return False


def build_inner_zip() -> int:
    count = 0
    with zipfile.ZipFile(INNER_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if _should_exclude(rel):
                continue
            zf.write(p, arcname=str(rel))
            count += 1
    return count


def locate_or_fetch_csv(target: Path) -> str:
    candidates = [
        ROOT / "known_exploited_vulnerabilities.csv",
        ROOT / "data" / "known_exploited_vulnerabilities.csv",
        Path.home() / "Downloads" / "known_exploited_vulnerabilities.csv",
    ]
    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 1000:
            shutil.copy2(cand, target)
            return f"copied from {cand}"

    urllib.request.urlretrieve(CISA_URL, target)
    return f"downloaded from {CISA_URL}"


def main() -> None:
    file_count = build_inner_zip()
    print(f"Built {INNER_ZIP} ({file_count} files, {INNER_ZIP.stat().st_size / 1024:.1f} KB)")

    csv_stage = OUT_DIR / "known_exploited_vulnerabilities.csv"
    csv_source = locate_or_fetch_csv(csv_stage)
    print(f"Staged KEV CSV ({csv_source}, {csv_stage.stat().st_size / 1024:.1f} KB)")

    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as bz:
        bz.write(INNER_ZIP, arcname="DistillKit.zip")
        bz.write(csv_stage, arcname="known_exploited_vulnerabilities.csv")

    print(
        f"Created {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
