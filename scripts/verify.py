from __future__ import annotations

import os
import subprocess
import sys


def run_step(name: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> None:
    print(f"\n[verify] {name}")
    print(f"[verify] $ {' '.join(cmd)}")
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"[verify] FAILED: {name}")
        raise SystemExit(result.returncode)
    print(f"[verify] OK: {name}")


def main() -> None:
    python = sys.executable
    fast_env = {
        "SUPPORTIQ_FAST_EMBEDDINGS": "true",
        "ENABLE_RERANKER": "false",
    }

    run_step("Compile sources", [python, "-m", "compileall", "src", "scripts", "loadtest"])
    run_step("Ruff lint", [python, "-m", "ruff", "check", "."])
    run_step("Black format check", [python, "-m", "black", "--check", "."])
    run_step("Secret scan", [python, "scripts/scan_secrets.py"])
    run_step("Unit tests", [python, "-m", "pytest", "-q"], extra_env=fast_env)
    run_step("Build sample index", [python, "scripts/build_index.py"], extra_env=fast_env)
    run_step("Run evaluation", [python, "-m", "src.supportiq.eval.run_eval"], extra_env=fast_env)
    run_step(
        "Short benchmark (skip if server not running)",
        [
            python,
            "scripts/benchmark.py",
            "--n",
            "20",
            "--concurrency",
            "5",
            "--skip-if-unavailable",
        ],
    )
    print("\n[verify] All checks passed.")


if __name__ == "__main__":
    main()
