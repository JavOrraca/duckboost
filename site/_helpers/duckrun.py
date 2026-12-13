"""Run duckboost SQL through the repo's release DuckDB shell.

Every call starts a new in-memory database. Display helpers print a ```sql
fence and the shell's box output so Quarto pages can hide this module
(`echo: false`, `output: asis`).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DUCKDB = REPO_ROOT / "build" / "release" / "duckdb"
EXTENSION = REPO_ROOT / "build" / "release" / "extension" / "duckboost" / "duckboost.duckdb_extension"

# Relative to the repository root. The shell is started with that cwd.
LOAD = "LOAD 'build/release/extension/duckboost/duckboost.duckdb_extension';"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _require_binary() -> None:
    if not DUCKDB.is_file():
        raise FileNotFoundError(
            f"DuckDB binary not found at {DUCKDB}. Run `make` first."
        )


def run_sql(sql: str, *, json_output: bool = False) -> str:
    """Execute SQL in a fresh in-memory database. Raises on a non-zero exit."""
    from _helpers.example_data import rewrite_https_csv_for_exec

    _require_binary()
    # Printed vignette SQL uses HTTPS CSVs; rewrite to a local cache for exec
    # when httpfs is unavailable on this DuckDB pin.
    sql = rewrite_https_csv_for_exec(sql)
    cmd = [
        str(DUCKDB),
        "-unsigned",
        "-bail",
        "-json" if json_output else "-box",
        "-c",
        sql,
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = _ANSI.sub("", proc.stdout)
    stderr = _ANSI.sub("", proc.stderr)
    if proc.returncode != 0:
        detail = (stderr or stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"duckdb failed ({DUCKDB}):\n{detail}\n\nSQL:\n{sql}")
    return stdout


def parse_json_sets(text: str) -> list:
    decoder = json.JSONDecoder()
    index = 0
    sets: list = []
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        value, end = decoder.raw_decode(text, index)
        sets.append(value)
        index = end
    return sets


def show(sql: str, setup: str = "") -> None:
    """Print the SQL and its box output as Markdown.

    `setup` runs first in the same database but is not printed. It must not
    produce output (DDL only), or that output would appear under `sql`.
    """
    sql = sql.strip()
    setup = setup.strip()
    output = run_sql(f"{setup}\n{sql}" if setup else sql).rstrip()
    print(f"```sql\n{sql}\n```\n")
    print("```text")
    print(output)
    print("```")


def show_export_roundtrip(
    setup_sql: str, native_sql: str, export_sql: str, score_ddl: str
) -> None:
    """Compare predictions by ID across two DuckDB processes.

    The native query returns id, y and pred. The export keeps id alongside pred.

    The second shell's script is only `score_ddl` plus the generated SELECT.
    It does not call `duckboost_*`. This repository's `make` shell statically
    links duckboost, so the extension is still registered there; the scoring
    statements do not use it.
    """
    setup_sql = setup_sql.strip()
    native_sql = native_sql.strip()
    export_sql = export_sql.strip()
    score_ddl = score_ddl.strip()

    with_extension = f"{setup_sql}\n{native_sql}\n{export_sql}"
    sets = parse_json_sets(run_sql(with_extension, json_output=True))
    if len(sets) < 2:
        raise RuntimeError(
            "Expected native predictions and exported SQL as the last two result sets."
        )
    native_rows = sets[-2]
    export_rows = sets[-1]
    if len(export_rows) != 1:
        raise RuntimeError(f"Expected one exported SQL string, got {export_rows!r}")
    exported = next(iter(export_rows[0].values()))
    # Tree subqueries are named "_duckboost_trees". A real extension call is
    # an unprefixed duckboost_* function.
    if not isinstance(exported, str) or not exported.strip() or re.search(r"\bduckboost_", exported, re.I):
        raise RuntimeError("Exported SQL was empty or still calls duckboost.")

    plain_sql = f"{score_ddl}\n\n{exported.rstrip().rstrip(';')};"
    plain_sets = parse_json_sets(run_sql(plain_sql, json_output=True))
    if not plain_sets:
        raise RuntimeError("Plain-SQL session returned no rows.")
    plain_rows = plain_sets[-1]

    native = {row["id"]: row for row in native_rows}
    plain = {row["id"]: row for row in plain_rows}
    if len(native) != len(native_rows) or len(plain) != len(plain_rows):
        raise RuntimeError("Expected unique IDs for native and exported predictions.")
    if not native or native.keys() != plain.keys():
        raise RuntimeError("Native and exported predictions must cover the same holdout IDs.")
    differences = [abs(native[i]["pred"] - plain[i]["pred"]) for i in native]
    if not all(diff <= 1e-8 for diff in differences):
        raise RuntimeError(f"Exported predictions differ from duckboost_predict by up to {max(differences)}.")

    print(f"```sql\n{native_sql}\n\n{export_sql}\n```\n")
    print(
        "Open the example below and run it in a fresh DuckDB session. "
        "It rebuilds the test inputs in reverse ID order and runs the generated "
        "query using only ordinary SQL.\n"
    )
    print("<details>\n<summary>Show the test inputs and generated SQL</summary>\n")
    print(f"```sql\n{plain_sql}\n```\n\n</details>\n")
    print(
        f"We ran the query in a second DuckDB process and matched all **{len(native)}** "
        f"predictions by ID. The largest absolute difference before rounding was "
        f"**{max(differences):.3g}**.\n"
    )
    print("| ID | Actual | duckboost | Exported SQL |")
    print("|---:|---:|---:|---:|")
    for i, row in sorted(native.items()):
        print(f"| {i} | {row['y']:.2f} | {row['pred']:.3f} | {plain[i]['pred']:.3f} |")
