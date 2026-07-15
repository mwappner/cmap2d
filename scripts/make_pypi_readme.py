from __future__ import annotations

import re
from pathlib import Path

REPO_RAW_URL = "https://raw.githubusercontent.com/mwappner/cmap2d/main"
IMAGE_PATTERN = re.compile(r"(!\[[^\]]*\]\()([^)]+)(\))")


def replace_relative_image(match: re.Match[str]) -> str:
    prefix, url, suffix = match.groups()
    if "://" in url or url.startswith("#"):
        return match.group(0)
    return f"{prefix}{REPO_RAW_URL}/{url}{suffix}"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    readme = root / "README.md"
    pypi_readme = root / "README_PYPI.md"
    text = readme.read_text(encoding="utf-8")
    pypi_readme.write_text(IMAGE_PATTERN.sub(replace_relative_image, text), encoding="utf-8")


if __name__ == "__main__":
    main()
