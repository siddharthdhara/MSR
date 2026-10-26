"""Fail the build check if unresolved numerical placeholders remain."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors: list[str] = []
    tex = "\n".join(
        path.read_text()
        for path in (ROOT / "paper").glob("**/*.tex")
        if path.name != "numbers.tex"
    )
    defined = set(
        re.findall(
            r"csname num@([^\\]+?)\\endcsname",
            (ROOT / "paper" / "numbers.tex").read_text(),
        )
    )
    missing = sorted(
        key for key in set(re.findall(r"\\num\{([^}]+)\}", tex)) if key not in defined
    )
    if missing:
        errors.append("missing numerical macros: " + ", ".join(missing))

    for pdf in (ROOT / "paper" / "main.pdf", ROOT / "paper" / "supplement.pdf"):
        try:
            text = subprocess.run(
                ["pdftotext", "-layout", str(pdf), "-"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            errors.append(f"could not extract {pdf.name}: {exc}")
            continue
        if "??" in text:
            errors.append(f"{pdf.name}: unresolved '??' found")

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("manuscript placeholder check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
