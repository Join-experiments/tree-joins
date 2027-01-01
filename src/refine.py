import json
from witness import here, pool, vw
import numpy as np
import transport as tr


def better(H, old):
    orig = tr.linprog

    def solve(cost, **kw):
        kw.update(
            method="highs-ipm", options={"threads": 1, "time_limit": 3.0, "presolve": True}
        )
        ans = orig(np.minimum(cost, old["up"] + 1), **kw)
        if not ans.success:
            print(ans.message, flush=True)
        return ans

    try:
        tr.linprog = solve
        ret = tr.optimize(H, old, rounds=25, attempt_mip=False)
        vw.check(ret)
        return ret
    finally:
        tr.linprog = orig


if __name__ == "__main__":
    out = here / "more"
    out.mkdir(exist_ok=True)
    for i, r in enumerate(pool()):
        if r["lo"] == r["up"] or (r.get("dual") and i != 524):
            continue
        z = better(vw.key(r["H"]), r)
        print(i, z.get("rounds"), r["lo"], z["lo"], r["up"], z["up"], flush=True)
        if z["lo"] > r["lo"] or z["up"] < r["up"]:
            (out / f"{i}.json").write_text(json.dumps(z))
