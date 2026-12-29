"""Run the public guide's SQL for agents.qmd and copy the Markdown to Pages."""

import os
from pathlib import Path
import re
import shutil

GUIDE = Path(__file__).resolve().parents[2] / "AGENTS.md"


def example_results():
    import yaml

    from _helpers.duckrun import parse_json_sets, run_sql

    guide = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```sql\n(.*?)^```$", guide, re.M | re.S)
    sql = "\n".join(blocks)
    results = parse_json_sets(run_sql(sql, json_output=True))
    mass, species = results[-2][0], results[-1][0]
    if mass["test_birds"] != 69 or species["test_birds"] != 69:
        raise ValueError("Both examples should evaluate the same 69 test birds.")
    # Run the exact community example in a fresh session against the same local CSV.
    descriptor = GUIDE.parent / "docs" / "community_extensions_description.yml"
    hello_world = yaml.safe_load(descriptor.read_text(encoding="utf-8"))["docs"]["hello_world"]
    catalog_results = parse_json_sets(run_sql(hello_world, json_output=True))
    if catalog_results != [[mass]]:
        raise ValueError(f"The community example returned {catalog_results!r}, expected {mass!r}.")
    return mass, species


if __name__ == "__main__":
    output = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_site"))
    shutil.copyfile(GUIDE, output / "AGENTS.md")
