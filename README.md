# How Small Can a Tree Join Be Given Its Degree Sequences?

## Reproduce the results

Extract the archive and run the following command from this directory with Python 3.11. Keep assertions enabled.

    python verify.py

The offline checks take a few minutes and use only the standard library. Use `python verify.py --quick` to check the stored counts, timing summaries and solver answers, or `python verify.py -v` for individual results. A failed check stops the run and prints the failing assertion.

| Paper | What to inspect |
|---|---|
| Figure 1 | `data/example.sql` gives the 24-row partition. `src/example.py` enumerates assignments and checks the minimum of 17 and prefix bound of 16. |
| Sections 3–5 | `src/cube.py` and `src/additive.py` implement the tree algorithms. `results/checks.json` records the enumeration, matching and reduction tests. The randomized matching tests cover small instances. |
| Figure 3 and Table 3 | `results/scale.csv` and `results/bridge_times.csv` give individual timings in nanoseconds. `results/partition_results.csv` lists the 139 cases. Lowercase b is the support floor, uppercase B the additive floor. An empty totals field means no count occurs from B through B+6. |
| Table 4 | `results/stats/verified.csv` reports the comparison bound, verified lower bound and feasible upper bound as baseline, lb and ub. The 690 rows use 525 distinct histograms. `price_final.jsonl` stores one assignment and any price certificate per histogram. |
| Section 6.4 and Table 5 | `results/identity.csv` contains four estimator rows per eligible STATS-CEB subplan. `results/job/results.csv` contains one row per JOB-light query. `src/common_test.py` evaluates the two power-of-two policies. |

A primal entry is a zero-based row-major cell index and its multiplicity. A dual contains a positive denominator followed by integer prices in column order. The offline checks verify the margins, costs and price inequalities with integer arithmetic. STATS-CEB indices start at zero and JOB-light indices start at one.

## Optional runs with external data

Install the packages in `requirements.txt` in a Python 3.11 environment. Run these commands at the archive root. Use a fresh working directory for each new search. Solver time limits can affect the certificates found. Timing results depend on the machine.

### STATS-CEB

The input list in `data/inputs.csv` pins the eight tables and two SQL files to the [benchmark revision](https://github.com/Nathaniel-Han/End-to-End-CardEst-Benchmark/tree/670cb8d4bf4cbfa32f94fdf17f33973d3fd67d1b). The four published estimator files are included in SQL order. Their sources are in `data/estimates.json`. Use `--offline` with the fetch command to check an existing download.

    python src/fetch.py raw
    mkdir search
    python src/example.py raw
    python src/unreduced.py raw search
    python src/census.py raw search/census.json
    python src/partition_test.py search
    python src/reduce_star.py raw search
    python src/duckcheck.py raw search
    python src/identity.py raw

Compare the generated `identity.csv` with `results/identity.csv`. The other outputs go to `search/`. The identity experiment reuses the stored prices. To run the certificate search again after the steps above, use the following sequence.

    python src/certify.py search search 100000
    python src/transport.py search search 0 2
    python src/transport.py search search 1 2
    python src/witness.py
    python src/refine.py
    python src/polish.py
    python src/improve.py
    python src/collect.py
    python src/verify_workload.py search/final data

To repeat the scaling measurements, bridge timings or Z3 checks, run `python src/scale.py search`, `python src/bridge_oracle.py --time` or `python src/global_smt.py search`. The bridge timings go to `bridge_times.csv` in the working directory.

### JOB-light

Place [job-light.sql](https://raw.githubusercontent.com/andreaskipf/learnedcardinalities/50073283eacdea300d1dcd815c720f64e3d2d400/workloads/job-light.sql) and [job-light.csv](https://raw.githubusercontent.com/andreaskipf/learnedcardinalities/50073283eacdea300d1dcd815c720f64e3d2d400/workloads/job-light.csv) in `inputs/` with the original line endings. From the [JOB IMDb snapshot](https://event.cwi.nl/da/job/imdb.tgz), extract the CSV files for title, cast_info, movie_companies, movie_info, movie_info_idx and movie_keyword into the same directory. The import checks the row counts and handles one stray backslash in an unused title field.

    python src/job_import.py inputs rebuilt.duckdb
    python src/joblight.py inputs rebuilt.duckdb --out replay
    python src/job_solve.py replay
    python src/job_polish.py replay
    python src/job_check.py replay

Compare `replay/catalogs.jsonl` and `replay/results.csv` with their counterparts under `results/job/`. The archive contains reduced histograms and certificates. Obtain the original databases from their respective providers.
