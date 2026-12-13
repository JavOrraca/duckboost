-- Compare delivery windows in minutes on 1,200 synthetic orders in DuckDB 2.0.1.
-- Run in a fresh session with duckboost 0.1.0 or later installed.
LOAD duckboost;

-- Set the coverage goal and the limit on average width before testing.
SET VARIABLE alpha = 0.10;
SET VARIABLE width_budget = 15.5;
-- This setting affects only the final retrospective comparison.
SET VARIABLE matched_coverage = 0.90;

CREATE TEMP TABLE observations AS
WITH sampled AS (
    SELECT i AS id,
           (md5_number_lower('x-' || i) % 1000000) / 1000000.0 AS x,
           (md5_number_lower('noise-' || i) % 1000000) / 1000000.0 AS u
    FROM range(1200) t(i)
)
-- x is the fraction of the shift elapsed when the order came in.
-- y is the delivery time in minutes. Later orders have more variable times.
SELECT id, x, 30 + 10 * (sin(6 * x) + (0.2 + x) * (2 * u - 1)) AS y
FROM sampled;

CREATE TEMP TABLE fits AS
SELECT
    duckboost_train(y, [x], MAP {
        'objective':'quantile', 'quantile_alpha':'0.05', 'n_estimators':'30',
        'max_depth':'3', 'feature_names':'x'
    }) AS lo,
    duckboost_train(y, [x], MAP {
        'objective':'quantile', 'quantile_alpha':'0.5', 'n_estimators':'30',
        'max_depth':'3', 'feature_names':'x'
    }) AS med,
    duckboost_train(y, [x], MAP {
        'objective':'quantile', 'quantile_alpha':'0.95', 'n_estimators':'30',
        'max_depth':'3', 'feature_names':'x'
    }) AS hi
FROM observations WHERE id < 700;

CREATE TEMP TABLE intervals AS
SELECT duckboost_calibrate_interval(lo, med, hi, getvariable('alpha'), y, [x]) AS model
FROM fits, observations WHERE id BETWEEN 700 AND 899;

CREATE TEMP TABLE holdout AS SELECT * FROM observations WHERE id >= 900;

-- %%
-- Fit ten historical medians on training rows only. Fall back to the training
-- median if a bin has no history. Keep every calibration and holdout row.
CREATE TEMP TABLE baseline AS
WITH centers AS (
    SELECT floor(10 * x) AS bin, median(y) AS center
    FROM observations WHERE id < 700 GROUP BY bin
)
SELECT id, y, coalesce(center, (SELECT median(y) FROM observations WHERE id < 700)) AS point
FROM observations LEFT JOIN centers ON floor(10 * x) = bin
WHERE id >= 700;

-- Apply the same split-conformal rank as duckboost to absolute errors.
CREATE TEMP TABLE radius AS
SELECT coalesce(
    list(abs(y - point) ORDER BY abs(y - point) ASC)
        [ceil((count(*) + 1) * (1 - getvariable('alpha')))::BIGINT],
    error('Insufficient calibration rows')
) AS r
FROM baseline WHERE id BETWEEN 700 AND 899;

CREATE TEMP TABLE bands AS
WITH predicted AS (
    SELECT id, y, duckboost_predict_interval(model, [x]) AS b,
           (model::JSON->>'correction')::DOUBLE AS c
    FROM holdout, intervals
)
SELECT 'grouped median' AS method, id, y, point - r AS lo, point, point + r AS hi
FROM baseline, radius WHERE id >= 900
UNION ALL
SELECT 'duckboost', id, y, b.lower, b.median, b.upper FROM predicted
UNION ALL
-- Reverse the signed correction to see the original sorted quantile band.
SELECT 'before calibration', id, y, b.lower + c, b.median, b.upper - c FROM predicted;

-- %%
-- To use your own predictions, supply bands(method, id, y, lo, point, hi).
-- Use one row per method per ID, identical outcomes and finite values throughout.
SELECT method, count(*) AS n, count_if(y BETWEEN lo AND hi)::BIGINT AS covered,
       round(covered / n, 4) AS coverage, round(avg(abs(y - point)), 4) AS mae,
       round(avg(greatest(0, hi - lo)), 4) AS mean_width,
       avg(greatest(0, hi - lo)) <= getvariable('width_budget') AS in_budget
FROM bands GROUP BY method ORDER BY method ASC;

-- %%
-- Retrospective only. Never use these holdout adjustments for future predictions.
-- The kth smallest signed score gives the least symmetric change per side
-- needed to cover at least k rows. Ties may put covered above requested.
WITH scores AS (
    SELECT method, hi - lo AS width, greatest(lo - y, y - hi) AS score
    FROM bands WHERE method <> 'before calibration'
), adjustments AS (
    SELECT method, ceil(count(*) * getvariable('matched_coverage'))::BIGINT AS k,
           list(score ORDER BY score ASC)[k] AS delta
    FROM scores GROUP BY method
)
SELECT method, k AS requested, count_if(score <= delta)::BIGINT AS covered,
       count(*) AS n,
       round(covered / n, 4) AS coverage, round(delta, 5) AS per_side,
       round(avg(greatest(0, width + 2 * delta)), 4) AS mean_width
FROM scores JOIN adjustments USING (method)
GROUP BY method, k, delta ORDER BY method ASC;
