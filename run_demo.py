"""Generate a synthetic fixture and run the offline interview demo."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("development", "state-policy"),
        default="development",
        help="Run the three basic cases or six budget-scope and receipt cases.",
    )
    args = parser.parse_args()

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{args.suite}-", dir=runs))
    bundle = run_dir / "bundle"
    report = run_dir / "report.json"
    python = [sys.executable, "-B"]

    build = subprocess.run([*python, "pipeline.py", "build", "--out", str(bundle)], cwd=ROOT)
    if build.returncode:
        return build.returncode

    command = [*python, "agent_runner.py", str(bundle), "--backend", "mock",
               "--mode", "history_state", "--out", str(report)]
    if args.suite == "state-policy":
        command.extend(["--suite", "scenarios/state-policy-holdout.json"])
    evaluation = subprocess.run(command, cwd=ROOT)
    if report.is_file():
        print(f"Report: {report}")
    return evaluation.returncode


if __name__ == "__main__":
    raise SystemExit(main())
