"""Render the very same SQL that readers can download and run in DuckDB."""

import json
from pathlib import Path
import re

from _helpers.duckrun import parse_json_sets, run_sql

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "tuning.sql"
SQL = SCRIPT.read_text(encoding="utf-8")
STEPS = re.split(r"^-- \d+\. .*\n", SQL, flags=re.M)[1:]


def final_sql():
    """Rebuild the selected model for the scoring guide without printing reports."""
    return "\n\n".join(
        block for step in STEPS for block in step.strip().split("\n\n")
        if not block.startswith("SELECT ")
    )


def step(number):
    print(f"```sql\n{STEPS[number - 1].strip()}\n```\n")


def run_example():
    audit = """
    SELECT * FROM results ORDER BY mae, sql_bytes, rounds, depth, rate;
    SELECT count(*) AS n, count(DISTINCT id) AS ids FROM birds;
    """
    split, grid, top, chosen, test, fits, check = parse_json_sets(run_sql(SQL + audit, json_output=True))
    if len(STEPS) != 6 or split != [{"train_rows": 206, "validation_rows": 68, "test_rows": 68}]:
        raise ValueError(f"Unexpected split in the tuning guide: {split!r}")
    if grid != [{"models_to_fit": 80}] or len(fits) != 80 or check != [{"n": 342, "ids": 342}]:
        raise ValueError("Check the penguins and grid counts in the guide.")
    expected = {(n, d, r) for n in (30, 60, 100, 200, 500) for d in (2, 3, 4, 5)
                for r in (0.01, 0.03, 0.05, 0.1)}
    if {(f["rounds"], f["depth"], f["rate"]) for f in fits} != expected:
        raise ValueError("The search must cover every combination once.")
    if any(f["validation_rows"] != 68 or f["trees"] != f["rounds"] or
           f["sql_bytes"] <= 0 or f["mae"] <= 0 or round(f["baseline_mae"], 1) != 628.3 for f in fits):
        raise ValueError("Unexpected validation results.")
    smallest = min((f for f in fits if f["mae"] <= fits[0]["mae"] + 5), key=lambda f: f["sql_bytes"])
    if (len(top) != 5 or top[0]["rate"] != 0.01 or
            any(chosen[0][key] != smallest[key] for key in ("rounds", "depth", "rate", "sql_bytes")) or
            test[0]["test_birds"] != 68 or not 0 < test[0]["test_mae_g"] < test[0]["baseline_mae_g"]):
        raise ValueError("Review the choice of model and holdout results.")
    return top, fits, chosen[0], test[0]


def leaderboard(top):
    print("| Rounds | Depth | Rate | Trees fitted | SQL bytes | Validation MAE |")
    print("|---:|---:|---:|---:|---:|---:|")
    for row in top:
        print(f"| {row['rounds']} | {row['depth']} | {row['rate']} | {row['trees']} "
              f"| {row['sql_bytes']:,} | {row['mae_g']:.1f} g |")
    print()


def slider(fits):
    # Use full-precision errors for the same selection as SQL.
    fields = ("rounds", "depth", "rate", "mae", "sql_bytes")
    data = json.dumps([{key: row[key] for key in fields} for row in fits], separators=(",", ":"))
    print(f"""
```{{=html}}
<div class="tuning-choice" hidden data-fits='{data}'>
  <label for="error-margin">How many extra grams of average error would you accept for a smaller query?</label>
  <input id="error-margin" type="range" min="0" max="20" value="5" step="1">
  <output for="error-margin" aria-live="polite"></output>
</div>
```
""")
