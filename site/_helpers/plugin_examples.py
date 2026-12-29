"""Exercise the single-skill uploads in isolated directories at render time."""

import base64
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from _helpers.duckrun import DUCKDB, REPO_ROOT, parse_json_sets, run_sql
from _helpers.plugin_downloads import OUTPUT, VERSION


def run_plugin(skill, script, *args, save=False):
    name = f"duckboost-{skill}"
    with TemporaryDirectory() as folder, ZipFile(OUTPUT / f"{name}-{VERSION}.zip") as archive:
        root = Path(folder)
        for item in {"data/penguins.csv", "scripts/workflow.py", f"scripts/{script}.py"}:
            path = root / item
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read(f"{name}/{item}"))
        if (root / "data/penguins.csv").read_bytes() != (REPO_ROOT / "data/penguins.csv").read_bytes():
            raise ValueError("The packaged penguins data differs from the website sample.")
        command = [
            sys.executable, f"scripts/{script}.py", "data/penguins.csv", "--duckdb", str(DUCKDB),
            "--target", "body_mass_g", "--numeric", "bill_length_mm", "bill_depth_mm",
            "flipper_length_mm", "--categorical", "island", "sex", *args,
        ]
        if save:
            pilot = run_plugin("tune", "tune", "--plan", "balanced")
            (root / "pilot.json").write_text(json.dumps(pilot), encoding="utf-8")
            command.extend(["--pilot-report", "pilot.json", "--output", "mass.sql"])
        results = json.loads(subprocess.check_output(command, cwd=root))
        if save:
            return results, (root / "mass.sql").read_bytes()
        return results


def table(rows):
    print("| Fit | Trees | Depth | Rate | Average miss | SQL bytes |")
    print("|:---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['plan']} | {r['trees']} | {r['max_depth']} | {r['learning_rate']} "
              f"| {r['model_mae']:.1f} g | {r['sql_bytes']:,} |")
    print()


def tuning_results():
    runs = {plan: run_plugin("tune", "tune", "--plan", plan)
            for plan in ("preview", "balanced", "thorough")}
    if [len(rows) for rows in runs.values()] != [3, 6, 18]:
        raise ValueError("Unexpected pilot or search count.")
    for rows in runs.values():
        for r in rows:
            if (r["stage"], r["train_rows"], r["eval_rows"]) != ("validation", 206, 68):
                raise ValueError("The tuning example requires the same validation split.")
    return runs


def compare(runs):
    best = [min(runs[k], key=lambda r: r["model_mae"]) for k in ("balanced", "thorough")]
    if (best[0]["trees"], best[0]["max_depth"], best[0]["learning_rate"]) != (30, 2, 0.1):
        raise ValueError("Review settings in workflow.qmd after a change in tuning results.")
    table([runs["preview"][0], *best])
    print(f"The best Thorough model saved **{best[0]['model_mae'] - best[1]['model_mae']:.1f} g** "
          f"over the best Balanced model. Its query was **{best[1]['sql_bytes'] / best[0]['sql_bytes']:.1f} times** "
          "as large. With only 68 validation birds, a few grams could easily come down to which birds "
          "we sampled. We’ll take the smaller query.\n")
    # Only public aggregate metrics go to the interactive example.
    keys = ("model_mae", "trees", "max_depth", "learning_rate", "sql_bytes")
    data = json.dumps([{k: row[k] for k in keys} for row in runs["thorough"]])
    print(f"""\n```{{=html}}
<div class="tuning-choice" hidden data-fits='{data}'>
  <label for="error-margin">How many extra grams of average error would you accept for a smaller query?</label>
  <input id="error-margin" type="range" min="0" max="20" value="5" step="1">
  <output for="error-margin" aria-live="polite"></output>
</div>
```\n""")


def scoring_example(incoming):
    report, sql = run_plugin("export", "workflow", "--max-depth", "2", save=True)
    if not report["pilot_checked"] or report["checked_rows"] != 70 or report["sql_bytes"] != len(sql) or report["max_abs_error"] > 1e-8:
        raise ValueError("Check the saved file and native export verification.")
    result = parse_json_sets(run_sql(incoming + "\n" + sql.decode(), json_output=True))[-1]
    if {r["id"] for r in result} != {"P101", "P102"}:
        raise ValueError("The workflow lost a bird.")
    encoded = base64.b64encode(sql).decode()
    print(f"""\n```{{=html}}
<p><a download="mass.sql" href="data:text/plain;base64,{encoded}">Download mass.sql</a> ({len(sql):,} bytes)</p>
```\n""")
    return report, sorted(result, key=lambda r: r["id"])
