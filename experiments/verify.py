"""Check the exact release bytes of the measurements and frozen controls."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / "experiments/SHA256SUMS"
    checked = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if name in checked or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Invalid manifest entry: {name}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or modified input: {name}")
        checked.add(name)
    if not checked:
        raise SystemExit("No inputs listed")
    print(f"Verified {len(checked)} data files and frozen inputs.")


if __name__ == "__main__":
    main()
