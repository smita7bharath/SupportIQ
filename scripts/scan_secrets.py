from __future__ import annotations

import argparse
import re
from pathlib import Path

DEFAULT_EXCLUDES = {
    ".git",
    ".venv",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    "data/index",
}

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"),
    re.compile(r"(?i)secret[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"),
]


def is_text_file(path: Path) -> bool:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".index", ".pkl"}:
        return False
    return True


def should_skip(path: Path, root: Path) -> bool:
    rel = path.relative_to(root).as_posix()
    for prefix in DEFAULT_EXCLUDES:
        if rel == prefix or rel.startswith(f"{prefix}/"):
            return True
    return False


def scan_repo(root: Path) -> list[str]:
    findings: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or should_skip(path, root) or not is_text_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        rel = path.relative_to(root).as_posix()
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"{rel}: matched pattern `{pattern.pattern}`")
                break
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan repository for obvious secrets")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    findings = scan_repo(root)
    if findings:
        print("Secret scan failed. Potential secrets detected:")
        for item in findings:
            print(f" - {item}")
        raise SystemExit(1)

    print("Secret scan passed: no obvious secrets found.")


if __name__ == "__main__":
    main()
