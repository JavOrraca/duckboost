"""Regression checks for the executable interval comparison in the documentation."""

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
        raise RuntimeError("Native and exported intervals must agree on all 300 holdout IDs.")

    def check(rows, columns, expected):
        actual = [tuple(row[key] for key in columns.split()) for row in rows]
        if actual != expected:
            raise RuntimeError(f"Unexpected interval results for {columns}: {actual!r}")

    check(observed, "method n covered coverage mae mean_width in_budget", [
        ("before calibration", 300, 258, 0.86, 3.7180, 14.6739, True),
        ("duckboost", 300, 264, 0.88, 3.7180, 14.9679, True),
        ("grouped median", 300, 269, 0.8967, 3.9277, 16.2175, False),
    ])
    columns = "method requested covered n coverage per_side mean_width"
    check(adjusted, columns, [
        ("duckboost", 270, 270, 300, 0.90, 0.18825, 15.3444),
        ("grouped median", 270, 270, 300, 0.90, 0.03511, 16.2877),
    ])
    check(low, "method requested covered mean_width", [
        ("duckboost", 240, 240, 13.4213),
        ("grouped median", 240, 240, 12.2107),
    ])
    check(high, "method requested covered mean_width", [
        ("duckboost", 285, 285, 16.3490),
        ("grouped median", 285, 285, 18.2880),
    ])
    check(edge, columns, [("tied", 2, 3, 5, 0.60, -2, 1.2)])
    return observed, {80: low, 90: adjusted, 95: high}
