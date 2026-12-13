"""Regression checks for the executable interval comparison in the field guide."""

from _helpers.duckrun import parse_json_sets, run_sql


def check_interval_widths(fit_and_calibrate, make_bands, frozen, matched):
    parity = """
    SET VARIABLE export_bands = (
        SELECT duckboost_interval_to_sql(model, 'holdout', ['x'], ['id']) FROM intervals
    );
    WITH native AS (SELECT * FROM bands WHERE method = 'duckboost'),
         exported AS (SELECT * FROM query(getvariable('export_bands')))
    SELECT count(*) = 300 AND count(DISTINCT holdout.id) = 300
           AND count_if(lo = lower AND point = median AND hi = upper) = 300 AS same
    FROM holdout FULL JOIN native USING (id) FULL JOIN exported USING (id);
    """
    # Rank 2 hits a tie at -2. The last two intervals shrink to empty sets.
    tied = """
    SET default_order = 'DESC';
    SET VARIABLE alpha = 0.60;
    CREATE OR REPLACE TEMP TABLE bands AS
    SELECT 'tied' AS method, * FROM (VALUES
        (0, 3, 8), (0, 2, 6), (0, 2, 4), (0, 1, 1), (0, 2, 1)
    ) AS t(lo, y, hi);
    """
    sql = "\n".join([fit_and_calibrate, make_bands, frozen, matched, parity, tied, matched])
    observed, adjusted, exported, edge = parse_json_sets(run_sql(sql, json_output=True))
    if exported != [{"same": True}]:
        raise RuntimeError("Native and exported intervals must agree on all 300 holdout IDs.")

    def check(rows, columns, expected):
        actual = [tuple(row[key] for key in columns.split()) for row in rows]
        if actual != expected:
            raise RuntimeError(f"Unexpected interval results for {columns}: {actual!r}")

    check(observed, "method n covered coverage mae mean_width in_budget", [
        ("before calibration", 300, 258, 0.86, 0.3718, 1.4674, True),
        ("duckboost", 300, 264, 0.88, 0.3718, 1.4968, True),
        ("grouped median", 300, 269, 0.8967, 0.3928, 1.6217, False),
    ])
    columns = "method requested covered n coverage per_side mean_width"
    check(adjusted, columns, [
        ("duckboost", 270, 270, 300, 0.90, 0.01882, 1.5344),
        ("grouped median", 270, 270, 300, 0.90, 0.00351, 1.6288),
    ])
    check(edge, columns, [("tied", 2, 3, 5, 0.60, -2, 1.2)])
