"""Propose assignments and integer prices for JOB-light. Run job_check.py afterwards."""

from pathlib import Path
import json
import sys

from math import prod
from certify import key, seed
from transport import optimize


ROOT = Path(__file__).resolve().parent.parent


def retry(H, r):
    import transport as tr
    import numpy as np

    original = tr.linprog

    def solve(cost, **kw):
        kw.update(
            method="highs-ipm", options={"threads": 1, "time_limit": 45, "presolve": True}
        )
        out = original(np.minimum(cost, r["up"] + 1), **kw)
        if not out.success:
            print(out.message, flush=True)
        return out

    try:
        tr.linprog = solve
        return optimize(H, r, rounds=40, attempt_mip=True)
    finally:
        tr.linprog = original


def replay_directory():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "replay"
    if out.resolve() == (ROOT / "results/job").resolve():
        raise ValueError("Keep the archived proofs intact. Use a separate replay directory.")
    return out


def main(out):
    with (out / "proofs.jsonl").open("w") as f:
        for line in (out / "catalogs.jsonl").read_text().splitlines():
            z = json.loads(line)
            H = key([h for h in z["H"] if len(h) > 1])
            if len(H) < 3:
                continue
            assert len(H) <= 4 and prod(h[-1][0] for h in H) * z["n"] < 2**63
            _, up, (ids, counts) = seed(H)
            rec = dict(lo=0, up=up, primal=[[int(i), int(c)] for i, c in zip(ids, counts)])
            r = optimize(H, rec, rounds=40, attempt_mip=True)
            if r["lo"] < r["up"]:
                r = retry(H, r)
            r["query"] = z["query"]
            print(z["query"], r["lo"], r["up"], r.get("rounds"), flush=True)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    main(replay_directory())
