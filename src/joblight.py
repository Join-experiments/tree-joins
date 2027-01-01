"""Run every original JOB-light statement on the JOB snapshot; export no movie IDs."""

from pathlib import Path
from collections import Counter
from math import prod
from hashlib import sha256
import argparse
import json
import re
import numpy as np
import duckdb

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = {
    "title t": ("id kind_id production_year", [0, 3, 4], 2528312),
    "cast_info ci": ("movie_id role_id", [2, 6], 36244344),
    "movie_companies mc": ("movie_id company_id company_type_id", [1, 2, 3], 2609129),
    "movie_info mi": ("movie_id info_type_id", [1, 2], 14835720),
    "movie_info_idx mi_idx": ("movie_id info_type_id", [1, 2], 1380035),
    "movie_keyword mk": ("movie_id keyword_id", [1, 2], 4523930),
}


def run(d, db, out):
    data = (d / "job-light.sql").read_bytes()
    assert (
        sha256(data).hexdigest()
        == "72e4c87c853508ff2b30ca3273abe8063edf0a72837ee16aaa96aa207cea24ec"
    )
    published = (d / "job-light.csv").read_bytes()
    assert (
        sha256(published).hexdigest()
        == "1177dbb048477e0ff270b06d05935d26b76e0d7d7a7d3a70df371b5ee0a20ccf"
    )
    truth = [int(r.rsplit("#", 1)[1]) for r in published.decode("ascii").splitlines()]
    assert len(truth) == 70
    con = duckdb.connect(str(db), read_only=True)
    con.execute("SET threads=4")
    for name, (_, _, n) in SCHEMA.items():
        assert con.execute("SELECT count(*) FROM " + name).fetchall() == [(n,)]
    sql = data.decode("ascii").splitlines()
    assert len(sql) == 70
    out.mkdir(parents=True, exist_ok=True)
    # A failed replay must not leave a truncated catalog in the evidence folder.
    if out.resolve() == (ROOT / "results/job").resolve():
        raise ValueError("Use a separate replay directory for regenerated catalogs.")
    with (out / "catalogs.jsonl").open("w") as f:
        for i, q in enumerate(sql, 1):
            tables, cond = re.fullmatch(r"SELECT COUNT\(\*\) FROM (.+) WHERE (.+);", q).groups()
            predicates = set(cond.split(" AND "))
            parts = []
            for name in tables.split(","):
                cols = SCHEMA[name][0].split()
                alias = name.split()[1]
                if alias != "t":
                    predicates.remove("t.id=" + alias + ".movie_id")
                filters = sorted(
                    x
                    for x in predicates
                    if any(
                        re.fullmatch(re.escape(alias + "." + c) + r"[=<>]\d+", x) for c in cols
                    )
                )
                predicates.difference_update(filters)
                parts.append(
                    "(SELECT "
                    + cols[0]
                    + " AS k,count(*) AS n"
                    + str(len(parts))
                    + " FROM "
                    + name
                    + (" WHERE " + " AND ".join(filters) if filters else "")
                    + " GROUP BY 1) a"
                    + str(len(parts))
                )
            assert not predicates
            raw = con.execute(q).fetchall()[0][0]
            groups = con.execute(
                "SELECT * FROM "
                + parts[0]
                + "".join(" JOIN " + s + " USING(k)" for s in parts[1:])
            ).fetchnumpy()
            keys = groups["k"]
            M = np.array([groups["n" + str(j)] for j in range(len(parts))])
            assert len(keys) > 0 and int(M.min()) > 0
            assert prod(int(r.max()) for r in M) * len(keys) < 2**63
            assert int(M.prod(axis=0).sum()) == raw == truth[i - 1]
            h = [sorted(Counter(map(int, r)).items()) for r in M]
            hot = np.lexsort((keys, -M.max(axis=0)))[:16]
            z = dict(
                query=i, tables=tables, A=int(raw), n=len(keys), H=h, cells=M[:, hot].T.tolist()
            )
            print(json.dumps(z, separators=(",", ":")), file=f, flush=True)
            print(i, len(keys), int(raw), [len(col) for col in h], flush=True)
    con.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "replay")
    args = p.parse_args()
    run(args.input, args.database, args.out)
