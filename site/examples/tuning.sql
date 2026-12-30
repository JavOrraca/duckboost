-- Run in a fresh DuckDB CLI with duckboost installed. For an offline run
-- replace the URL with the path to the bundled data/penguins.csv.
-- 1. Split the birds once, before trying any settings
LOAD duckboost;
SET preserve_insertion_order = true;

CREATE TEMP TABLE birds AS
WITH source AS (
  SELECT row_number() OVER () AS id, body_mass_g::DOUBLE AS mass,
         struct_pack(bill_length_mm := bill_length_mm::DOUBLE,
                     bill_depth_mm := bill_depth_mm::DOUBLE,
                     flipper_length_mm := flipper_length_mm::DOUBLE,
                     island := island, sex := sex) AS features
  FROM read_csv(
    'https://raw.githubusercontent.com/JavOrraca/duckboost/main/data/penguins.csv',
    nullstr = 'NA', hive_partitioning = false
  )
)
SELECT *, ntile(5) OVER (ORDER BY hash(id, 42::BIGINT), id) AS fold
FROM source WHERE isfinite(mass);

SELECT countif(fold <= 3)::INTEGER AS train_rows,
       countif(fold = 4)::INTEGER AS validation_rows,
       countif(fold = 5)::INTEGER AS test_rows
FROM birds;

-- 2. Edit these three lists to change the search
CREATE TEMP TABLE grid AS
SELECT DISTINCT rounds, depth, rate::DOUBLE AS rate
FROM unnest([30, 60, 100, 200, 500]) AS t(rounds)
CROSS JOIN unnest([2, 3, 4, 5]) AS d(depth)
CROSS JOIN unnest([0.01, 0.03, 0.05, 0.1]) AS r(rate);

SELECT count(*) AS models_to_fit FROM grid;

-- 3. Fit one model per combination on the same training rows
CREATE TEMP MACRO settings(n, d, r) AS MAP {
  'task':'regression', 'numeric_imputation':'median', 'seed':'42',
  'n_estimators':n::VARCHAR, 'max_depth':d::VARCHAR,
  'learning_rate':r::VARCHAR
};

CREATE TEMP TABLE fits AS
SELECT rounds, depth, rate, median(mass) AS guess,
       duckboost_train_raw(mass, features, settings(rounds, depth, rate)) AS model
FROM grid CROSS JOIN birds
WHERE fold <= 3
GROUP BY rounds, depth, rate;

-- 4. Rank by mean absolute error on validation birds only
CREATE TEMP TABLE results AS
WITH validation AS (
  SELECT list(struct_pack(mass := mass, features := features)) AS sample
  FROM birds WHERE fold = 4
)
SELECT rounds, depth, rate, len(sample) AS validation_rows,
       list_avg(list_transform(sample, lambda b: abs(b.mass - guess))) AS baseline_mae,
       list_avg(list_transform(sample, lambda b:
         abs(b.mass - duckboost_predict_raw(model, b.features)))) AS mae,
       json_array_length(model, '$.model.trees')::INTEGER AS trees,
       octet_length(encode(duckboost_to_sql_raw(
         model, 'incoming', MAP {'keep_columns':'id'}
       ))) AS sql_bytes
FROM fits CROSS JOIN validation;

SELECT rounds, depth, rate, trees, sql_bytes,
       round(baseline_mae, 1) AS baseline_mae_g, round(mae, 1) AS mae_g
FROM results ORDER BY mae, sql_bytes, rounds, depth, rate LIMIT 5;

-- 5. Choose the smallest scoring query within five grams of the best
SET VARIABLE margin_g = 5;
CREATE TEMP TABLE chosen AS
SELECT * FROM results
WHERE mae <= (SELECT min(mae) FROM results) + getvariable('margin_g')
ORDER BY sql_bytes, mae, rounds, depth, rate LIMIT 1;

SELECT rounds, depth, rate, trees, sql_bytes, round(mae, 1) AS mae_g FROM chosen;

-- 6. Only after choosing, refit and evaluate once on the untouched test birds
CREATE TEMP TABLE final_fit AS
SELECT rounds, depth, rate, median(mass) AS guess,
       duckboost_train_raw(mass, features, settings(rounds, depth, rate)) AS model
FROM chosen CROSS JOIN birds
WHERE fold <= 4
GROUP BY rounds, depth, rate;

SELECT count(*) AS test_birds,
       round(avg(abs(mass - guess)), 1) AS baseline_mae_g,
       round(avg(abs(mass - duckboost_predict_raw(model, features))), 1) AS test_mae_g
FROM final_fit CROSS JOIN birds WHERE fold = 5;
