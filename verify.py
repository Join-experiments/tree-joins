"""Run the offline checks for the tree join experiments."""

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
QUICK = ("tables", "common_test", "support", "job_check")
FULL = QUICK + (
    "check_stats",
    "check_certificates",
    "example",
    "structural",
    "bridge_check",
    "prefix_check",
    "partition_test",
    "bridge_oracle",
    "audit_small",
    "additive_check",
    "check_trees",
    "wires",
    "ethcheck",
    "interpolate_check",
    "pf_small",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="check the stored tables and solver answers"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show individual test output"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE. The tests use assertions.")
    checks = QUICK if args.quick else FULL
    for name in checks:
        print(f"{name}.py", flush=True)
        result = subprocess.run(
            [sys.executable, "-B", str(SRC / (name + ".py"))],
            stdout=None if args.verbose else subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode:
            if result.stdout:
                sys.stdout.buffer.write(result.stdout)
            raise SystemExit(f"{name}.py failed.")
    print(f"Passed {len(checks)} checks.")


if __name__ == "__main__":
    main()
