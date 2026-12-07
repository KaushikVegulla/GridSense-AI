"""Shared helpers for the Odisha Energy Innovation Hackathon 2027 Stage 2 build.

Data lives OUTSIDE this tree, in the goal's files/datasets/ folder
(S1/statement_1, S3/statement_3, S6/statement_6). Nothing here copies
the raw data anywhere: every read goes through DuckDB straight from the
parquet files, in place.

Rules that apply to everything built on top of this module:
- Never read the raw data into a repo, a public AI tool, or anywhere
  outside this machine. Delete the datasets by 31 Jan 2027 (NDA terms).
- Models may ONLY use features that also exist in the test split.
  Anything recorded at/after the outcome (inspection results, assessment
  amounts, billed energy, complaint type/office) is withheld in test
  and must never be a feature.
"""
from pathlib import Path

import duckdb

# Datasets live next to stage2/, under files/datasets/
STAGE2_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = STAGE2_DIR.parent / "datasets"

# problem -> {split -> {table -> relative path under datasets/}}
LAYOUT = {
    "S1": {
        "train": {"feeder_load_survey": "S1/statement_1/train/feeder_load_survey/*.parquet"},
        "val": {"feeder_load_survey": "S1/statement_1/val/feeder_load_survey/*.parquet"},
        "test": {"feeder_load_survey": "S1/statement_1/test/feeder_load_survey/*.parquet"},
        "reference": {"feeder_master": "S1/statement_1/reference/feeder_master.parquet"},
    },
    "S3": {
        "train": {
            "enforcement_inspections": "S3/statement_3/train/enforcement_inspections.parquet",
            "feeder_energy_monthly": "S3/statement_3/train/feeder_energy_monthly.parquet",
        },
        "val": {
            "enforcement_inspections": "S3/statement_3/val/enforcement_inspections.parquet",
            "feeder_energy_monthly": "S3/statement_3/val/feeder_energy_monthly.parquet",
        },
        "test": {
            "enforcement_inspections": "S3/statement_3/test/enforcement_inspections.parquet",
            "feeder_energy_monthly": "S3/statement_3/test/feeder_energy_monthly.parquet",
        },
    },
    "S6": {
        "train": {"complaints": "S6/statement_6/train/complaints.parquet"},
        "val": {"complaints": "S6/statement_6/val/complaints.parquet"},
        "test": {"complaints": "S6/statement_6/test/complaints.parquet"},
        "reference": {"response_time_rules": "S6/statement_6/reference/response_time_rules.parquet"},
    },
}


def _connect():
    return duckdb.connect()


def resolve(problem, split, table):
    """Absolute path (or glob) for one split of one table."""
    try:
        rel = LAYOUT[problem][split][table]
    except KeyError:
        raise ValueError(f"Unknown problem/split/table: {problem}/{split}/{table}")
    return str(DATASETS_DIR / rel)


def list_columns(path):
    """Column names of a parquet file (or first file of a glob)."""
    con = _connect()
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
    con.close()
    return [r[0] for r in rows]


def count_rows(path):
    """Row count of a parquet file or glob, streamed by DuckDB."""
    con = _connect()
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{path}')").fetchone()[0]
    con.close()
    return n


def read_parquet(path, columns=None, limit=None):
    """Read a parquet file/glob into a pandas DataFrame (columns optional)."""
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    sql = f"SELECT {cols} FROM read_parquet('{path}')"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    con = _connect()
    df = con.execute(sql).df()
    con.close()
    return df


def read_split(problem, split, table, columns=None, limit=None):
    """Read one train/val/test split of one table."""
    return read_parquet(resolve(problem, split, table), columns=columns, limit=limit)


def query(sql):
    """Run an arbitrary read-only DuckDB query and return a DataFrame."""
    con = _connect()
    df = con.execute(sql).df()
    con.close()
    return df
