-- Run in a fresh DuckDB session from the duckboost repository root.
-- Palmer penguins, CC0. Use the public CSV URL from the guide if needed.
LOAD duckboost;

-- Choose the target coverage and a hypothetical limit on average width in grams.
SET VARIABLE alpha = 0.10;
SET VARIABLE width_budget = 1550;
-- This setting affects only the final retrospective comparison.
SET VARIABLE matched_coverage = 0.90;

CREATE TEMP TABLE birds AS
SELECT species, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
FROM read_csv('data/penguins.csv', nullstr = 'NA')
WHERE body_mass_g IS NOT NULL;

-- Use the middle group exclusively for calibration. Settings are fixed in advance.
CREATE TEMP TABLE samples AS
FROM duckboost_initial_validation_split(
  'birds', prop := [0.6, 0.2], strata := species, seed := 42
);

CREATE TEMP TABLE observations AS
SELECT row_number() OVER (
           ORDER BY species, bill_length_mm, bill_depth_mm, flipper_length_mm
       ) AS id,
       split, species, bill_length_mm, bill_depth_mm, flipper_length_mm,
       duckboost_integer(species, ['Adelie','Chinstrap','Gentoo']) AS species_id,
       [bill_length_mm, bill_depth_mm, flipper_length_mm, species_id] AS features,
       body_mass_g AS y
FROM samples;

-- Feature 3 (zero-based) is the species code.
CREATE TEMP TABLE fits AS
SELECT
    duckboost_train(y, features, MAP {
        'objective':'quantile', 'quantile_alpha':'0.05', 'categorical_features':'3',
        'n_estimators':'30', 'max_depth':'3', 'learning_rate':'0.1', 'seed':'42'
    }) AS lo,
    duckboost_train(y, features, MAP {
        'objective':'quantile', 'quantile_alpha':'0.5', 'categorical_features':'3',
        'n_estimators':'30', 'max_depth':'3', 'learning_rate':'0.1', 'seed':'42'
    }) AS med,
    duckboost_train(y, features, MAP {
        'objective':'quantile', 'quantile_alpha':'0.95', 'categorical_features':'3',
        'n_estimators':'30', 'max_depth':'3', 'learning_rate':'0.1', 'seed':'42'
    }) AS hi
FROM observations WHERE split = 'train';

CREATE TEMP TABLE intervals AS
SELECT duckboost_calibrate_interval(lo, med, hi, getvariable('alpha'), y, features) AS model
FROM fits, observations WHERE split = 'validation';

CREATE TEMP TABLE holdout AS SELECT * FROM observations WHERE split = 'test';

-- %%
-- A simple guess uses the training median for each species.
CREATE TEMP TABLE baseline AS
WITH centers AS (
    SELECT species, median(y) AS center
    FROM observations WHERE split = 'train' GROUP BY species
)
SELECT id, split, y,
       coalesce(center, (SELECT median(y) FROM observations WHERE split = 'train')) AS point
FROM observations LEFT JOIN centers USING (species)
WHERE split <> 'train';

-- Apply the same split-conformal rank as duckboost to absolute errors.
CREATE TEMP TABLE radius AS
SELECT coalesce(
    list(abs(y - point) ORDER BY abs(y - point) ASC)
        [ceil((count(*) + 1) * (1 - getvariable('alpha')))::BIGINT],
    error('Insufficient calibration rows')
) AS r
FROM baseline WHERE split = 'validation';

CREATE TEMP TABLE bands AS
WITH predicted AS (
    SELECT id, y, duckboost_predict_interval(model, features) AS b,
           (model::JSON->>'correction')::DOUBLE AS c
    FROM holdout, intervals
)
SELECT 'grouped median' AS method, id, y, point - r AS lo, point, point + r AS hi
FROM baseline, radius WHERE split = 'test'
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
