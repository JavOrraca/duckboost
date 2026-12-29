"""Use the same Palmer penguins data and split definitions across the guides."""

PENGUINS_URL = "https://raw.githubusercontent.com/JavOrraca/duckboost/main/data/penguins.csv"
PENGUINS_FROM_URL = f"FROM read_csv('{PENGUINS_URL}', nullstr = 'NA')"

# Split before adding features. The split macros hash every column passed to them.
BIRDS = f"""
LOAD duckboost;
CREATE TEMP TABLE birds AS
SELECT species, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
{PENGUINS_FROM_URL}
WHERE body_mass_g IS NOT NULL;
"""
TWO_WAY = """
CREATE TEMP TABLE samples AS
FROM duckboost_initial_split('birds', prop := 0.8, strata := species, seed := 42);
"""
THREE_WAY = """
CREATE TEMP TABLE samples AS
FROM duckboost_initial_validation_split(
  'birds', prop := [0.6, 0.2], strata := species, seed := 42
);
"""


def rewrite_https_csv_for_exec(sql: str) -> str:
    """Run from the repository root using the bundled CSV, even without httpfs."""
    return sql.replace(PENGUINS_URL, "data/penguins.csv")
