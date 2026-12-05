"""Set each repository's ``role-*`` GitHub topic from ``repos.toml``.

Keeps every other topic a repository already has and replaces only the ``role-*`` one.
Needs the ``gh`` CLI signed in as an account that administers the repositories.

    python scripts/sync_repo_topics.py --dry-run   # show what would change
    python scripts/sync_repo_topics.py             # apply
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "repos.toml"


def load_registry(path: Path = REGISTRY) -> tuple[str, dict[str, dict]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return data["owner"], data["repos"]


def gh(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["gh", "api", *args], input=stdin, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print changes only")
    args = parser.parse_args(argv)

    owner, repos = load_registry()
    failed = 0
    for name, entry in repos.items():
        wanted = f"role-{entry['role']}"
        try:
            current = json.loads(gh(f"repos/{owner}/{name}/topics"))["names"]
        except RuntimeError as error:
            print(f"{name}: cannot read topics: {error}")
            failed += 1
            continue
        topics = [t for t in current if not t.startswith("role-")] + [wanted]
        if sorted(topics) == sorted(current):
            print(f"{name}: {wanted} (unchanged)")
            continue
        print(f"{name}: {', '.join(current) or '-'} -> {', '.join(topics)}")
        if args.dry_run:
            continue
        try:
            gh("-X", "PUT", f"repos/{owner}/{name}/topics", "--input", "-",
               stdin=json.dumps({"names": topics}))
        except RuntimeError as error:
            print(f"{name}: cannot set topics: {error}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
