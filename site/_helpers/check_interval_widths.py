"""Regression checks for the executable interval comparison in the documentation."""

from _helpers.duckrun import parse_json_sets, run_sql


def check_interval_widths(fit_and_calibrate, make_bands, frozen, matched):
    parity = """
    SET VARIABLE export_bands = (
        SELECT duckboost_interval_to_sql(model, 'holdout',
               ['bill_length_mm','bill_depth_mm','flipper_length_mm','species_id'], ['id'])
        FROM intervals
    );
    WITH native AS (SELECT * FROM bands WHERE method = 'duckboost'),
         exported AS (SELECT * FROM query(getvariable('export_bands')))
    SELECT count(*) = 69 AND count(DISTINCT holdout.id) = 69
           AND count_if(lo = lower AND point = median AND hi = upper) = 69 AS same
    FROM holdout FULL JOIN native USING (id) FULL JOIN exported USING (id);
    """
    # Rank 2 hits a tie at -2. The last two intervals shrink to empty sets.
    tied = """
    SET default_order = 'DESC';
    SET VARIABLE matched_coverage = 0.40;
    CREATE OR REPLACE TEMP TABLE bands AS
    SELECT 'tied' AS method, * FROM (VALUES
        (0, 3, 8), (0, 2, 6), (0, 2, 4), (0, 1, 1), (0, 2, 1)
    ) AS t(lo, y, hi);
    """
    # Keep the predictions fixed. Only the requested count changes across tabs.
    sql = "\n".join([
        fit_and_calibrate, make_bands, frozen, matched, parity,
        "SET VARIABLE matched_coverage = 0.80;", matched,
        "SET VARIABLE matched_coverage = 0.95;", matched,
        tied, matched,
    ])
    observed, adjusted, exported, low, high, edge = parse_json_sets(run_sql(sql, json_output=True))
    if exported != [{"same": True}]:
        raise RuntimeError("Native and exported intervals must agree on all 69 holdout IDs.")

    def check(rows, columns, expected):
        actual = [tuple(row[key] for key in columns.split()) for row in rows]
        if actual != expected:
            raise RuntimeError(f"Unexpected interval results for {columns}: {actual!r}")

    check(observed, "method n covered coverage mae mean_width in_budget", [
        ("before calibration", 69, 57, 0.8261, 244.7344, 1457.63, True),
        ("duckboost", 69, 66, 0.9565, 244.7344, 1918.4639, False),
        ("grouped median", 69, 63, 0.913, 378.6232, 1550.0, True),
    ])
    columns = "method requested covered n coverage per_side mean_width"
    check(adjusted, columns, [
        ("duckboost", 63, 63, 69, 0.913, -135.72673, 1647.0104),
        ("grouped median", 63, 63, 69, 0.913, 0.0, 1550.0),
    ])
    check(low, "method requested covered mean_width", [
        ("duckboost", 56, 56, 1348.0989),
        ("grouped median", 56, 56, 1150.0),
    ])
    check(high, "method requested covered mean_width", [
        ("duckboost", 66, 66, 1772.2438),
        ("grouped median", 66, 66, 1800.0),
    ])
    check(edge, columns, [("tied", 2, 3, 5, 0.60, -2, 1.2)])
    return observed, {80: low, 90: adjusted, 95: high}
