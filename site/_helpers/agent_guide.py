"""Run the public guide's SQL for agents.qmd and copy the Markdown to Pages."""

import os
from pathlib import Path
import re
import shutil

GUIDE = Path(__file__).resolve().parents[2] / "AGENTS.md"


def example_results():
    from _helpers.duckrun import parse_json_sets, run_sql

    guide = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```sql\n(.*?)^```$", guide, re.M | re.S)
    sql = "\n".join(blocks)
    results = parse_json_sets(run_sql(sql, json_output=True))
    duration, late = results[-2][0], results[-1][0]
    if duration["test_trips"] != 100 or late["test_trips"] != 100:
        raise ValueError("Both examples should evaluate the same 100 test trips.")
    return duration, late


if __name__ == "__main__":
    output = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_site"))
    shutil.copyfile(GUIDE, output / "AGENTS.md")
