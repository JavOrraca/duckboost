"""Render and verify the scoring file using the same DuckDB SQL readers run."""

from base64 import b64encode
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from _helpers.duckrun import parse_json_sets, run_sql
from _helpers.tuning import final_sql


INCOMING = """CREATE OR REPLACE TEMP VIEW incoming AS
SELECT * FROM (VALUES
  ('P101', ' 43.1 ', '17.2', '205', ' Dream ', 'male'),
  ('P102', NULL, '16.2', '216', 'New island', 'NA')
) t(id, bill_length_mm, bill_depth_mm, flipper_length_mm, island, sex);"""

EXPORT = r"""SET VARIABLE mass_sql = (
  SELECT $$WITH clean AS (
  SELECT id,
         try_cast(trim(COLUMNS(['bill_length_mm', 'bill_depth_mm',
                                'flipper_length_mm'])::VARCHAR,
                       E' \t\r\n' || chr(160)) AS DOUBLE),
         nullif(nullif(trim(COLUMNS(['island', 'sex'])::VARCHAR,
                            E' \t\r\n' || chr(160)), ''), 'NA')
  FROM incoming
)
SELECT * FROM ($$ ||
    duckboost_to_sql_raw(model, 'clean', MAP {'keep_columns':'id'}) ||
    ') AS scores;'
  FROM final_fit
);"""

SAVE = """COPY (SELECT getvariable('mass_sql')) TO 'my-mass.sql'
  (FORMAT CSV, HEADER false, QUOTE '', ESCAPE '');"""

# Full join and independent ID counts catch duplicated and missing predictions.
CHECK = """CREATE OR REPLACE TEMP VIEW incoming AS
SELECT id, unnest(features) FROM birds WHERE fold = 5;

WITH expected AS (
  SELECT id, duckboost_predict_raw(model, features) AS native
  FROM birds CROSS JOIN final_fit WHERE fold = 5
), exported AS (
  FROM query(getvariable('mass_sql'))
)
SELECT count(*) AS rows_checked, count(DISTINCT id) AS unique_ids,
       countif(abs(native - prediction) <= 1e-8)::INTEGER AS matches
FROM expected FULL JOIN exported USING (id);"""

# Probe expectations are specified independently of the generated cleaning SQL.
PROBES = """SELECT p.id, duckboost_predict_raw(model, p) AS prediction
FROM (VALUES
  ('P101', 43.1::DOUBLE, 17.2::DOUBLE, 205::DOUBLE, 'Dream', 'male'),
  ('P102', NULL, 16.2, 216, 'New island', NULL),
  ('P103', NULL, NULL, NULL, NULL, 'female')
) p(id, bill_length_mm, bill_depth_mm, flipper_length_mm, island, sex)
CROSS JOIN final_fit;"""


def scoring_example():
    """Check the displayed SQL, then replay the actual file in a fresh process."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        saved = root / "my-mass.sql"
        data = root / "check.parquet"
        save = SAVE.replace("my-mass.sql", saved.as_posix().replace("'", "''"))
        parquet = data.as_posix().replace("'", "''")
        audit = f"""
COPY (SELECT id::VARCHAR AS id, features, mass, guess,
             duckboost_predict_raw(model, features) AS native
      FROM birds CROSS JOIN final_fit WHERE fold = 5) TO '{parquet}';
SELECT json_array_length(model, '$.model.trees') AS trees,
       octet_length(encode(getvariable('mass_sql') || chr(10))) AS bytes
FROM final_fit;"""
        training = "\n".join([final_sql(), EXPORT, CHECK, save, PROBES, audit])
        checks, probes, info = parse_json_sets(run_sql(training, json_output=True))[-3:]
        if checks != [{"rows_checked": 68, "unique_ids": 68, "matches": 68}]:
            raise ValueError(f"Unexpected scoring comparison: {checks!r}")
        sql = saved.read_bytes()
        if len(sql) != info[0]["bytes"] or re.search(rb"\bduckboost_", sql, re.I):
            raise ValueError("Check the downloaded SQL for truncation and extension calls.")

        # Reverse input order and compare by ID, including an extra malformed row.
        verify = f"""
CREATE TEMP TABLE held_out AS FROM read_parquet('{parquet}');
SET enable_external_access = false;
{INCOMING}
CREATE TEMP TABLE batch AS FROM incoming;
CREATE OR REPLACE TEMP VIEW incoming AS
  SELECT id, unnest(features) FROM held_out
  UNION ALL FROM batch
  UNION ALL SELECT 'P103', 'oops', 'NaN', 'inf', ' ', E'\\tfemale\\n'
  ORDER BY id DESC;
SELECT id, native FROM held_out;
SELECT round(avg(abs(mass - guess)), 1) AS baseline_mae_g,
       round(avg(abs(mass - native)), 1) AS model_mae_g FROM held_out;
{sql.decode()}"""
        held_out, metrics, scores = parse_json_sets(run_sql(verify, json_output=True))

    expected = {r["id"]: r["native"] for r in held_out}
    expected.update({r["id"]: r["prediction"] for r in probes})
    actual = {r["id"]: r["prediction"] for r in scores}
    if len(scores) != 71 or len(expected) != 71 or actual.keys() != expected.keys():
        raise ValueError("The scoring file must preserve every unique bird ID.")
    if not all(abs(actual[k] - expected[k]) <= 1e-8 for k in expected):
        raise ValueError("The downloaded file and native model disagree.")
    print(f"""\n```{{=html}}
<p><a download="mass.sql" href="data:text/plain;base64,{b64encode(sql).decode()}">Download mass.sql</a> ({len(sql):,} bytes)</p>
```\n""")
    return actual, info[0] | metrics[0]
