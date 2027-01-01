"""Faster projection of the six raw JOB tables with DuckDB. Supply a fresh output file."""

from pathlib import Path
from joblight import SCHEMA
import sys
import duckdb


def project(folder, dest, reference=None):
    if dest.exists():
        raise FileExistsError(dest)
    db = duckdb.connect(str(dest))
    db.execute("SET threads=4")
    db.execute("SET memory_limit='3GB'")
    if reference:
        db.execute("ATTACH '" + str(reference).replace("'", "''") + "' AS orig (READ_ONLY)")
    for key, (cols, idx, n) in SCHEMA.items():
        name = key.split()[0]
        total = {
            "title": 12,
            "movie_companies": 5,
            "cast_info": 7,
            "movie_info": 5,
            "movie_info_idx": 5,
            "movie_keyword": 3,
        }[name]
        schema = "{" + ",".join("'s%d':'VARCHAR'" % j for j in range(total)) + "}"
        projection = ",".join("s%d::integer AS %s" % (j, k) for j, k in zip(idx, cols.split()))
        read = (
            r"""read_csv(?,delim=',',escape='\',quote='"',header=false,auto_detect=false,strict_mode=false,max_line_size=10000000,columns="""
            + schema
            + ")"
        )
        # This unquoted title ends in a literal backslash. Remove it so
        # the following comma stays a field delimiter. Do not touch source.
        source = folder / (name + ".csv")
        if name == "title":
            import tempfile

            temp = tempfile.TemporaryDirectory(dir=dest.parent)
            repaired = Path(temp.name) / "title.csv"
            data = source.read_bytes()
            bad = bytes([92]) + b",,1,2010,"
            assert data.count(bad) == 1
            repaired.write_bytes(data.replace(bad, bad[1:]))
            del data
            source = repaired
        db.execute(
            "CREATE TABLE " + name + " AS SELECT " + projection + " FROM " + read, [str(source)]
        )
        if name == "title":
            temp.cleanup()
        got = db.execute("SELECT count(*) FROM " + name).fetchall()[0][0]
        assert got == n, (name, n, got)
        if reference:
            # Sort both projections and compare each value, including nulls.
            import numpy as np

            q = "SELECT * FROM {}" + name + " ORDER BY ALL"
            l = db.execute(q.format("")).fetchnumpy()
            r = db.execute(q.format("orig.")).fetchnumpy()
            for k in cols.split():
                assert np.array_equal(np.ma.filled(l[k], -1), np.ma.filled(r[k], -1)), (name, k)
                assert np.array_equal(np.ma.getmaskarray(l[k]), np.ma.getmaskarray(r[k]))
            del l, r
        print(name, n, flush=True)
    db.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    project(*map(Path, sys.argv[1:]))
