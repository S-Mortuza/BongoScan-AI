"""Run the unit, end-to-end smoke, and all-notebook-cell validation suites."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str]) -> dict[str, object]:
    environment = dict(os.environ)
    environment.setdefault("MPLBACKEND", "Agg")
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (completed.stdout + "\n" + completed.stderr).strip()
    return {
        "command": command,
        "return_code": completed.returncode,
        "passed": completed.returncode == 0,
        "output_tail": combined[-5000:],
    }


def main() -> dict[str, object]:
    checks = [
        _run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        _run([sys.executable, "scripts/run_smoke_test.py"]),
        _run([sys.executable, "scripts/validate_notebook_offline.py"]),
    ]
    report = {
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }
    output = PROJECT_ROOT / "results" / "qa_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"status": report["status"], "report": str(output)}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()

