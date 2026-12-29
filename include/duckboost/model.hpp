//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckboost/model.hpp
//
// Unified tree-ensemble model format shared by all duckboost backends.
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/common/typedefs.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"

namespace duckdb {
class TaskScheduler;
namespace duckboost {

//! REFERENCE is the built-in native histogram trainer. JSON still serializes as "reference";
//! train/import options also accept the preferred alias "native".
enum class BoostBackend : uint8_t { REFERENCE = 0, XGBOOST = 1, LIGHTGBM = 2, CATBOOST = 3 };

enum class BoostTask : uint8_t { REGRESSION = 0, BINARY = 1, MULTICLASS = 2 };

enum class RegressionLoss : uint8_t { SQUARED_ERROR = 0, ABSOLUTE_ERROR = 1, QUANTILE = 2, EXPECTILE = 3 };

enum class GrowthPolicy : uint8_t { DEPTHWISE = 0, LOSSGUIDE = 1, OBLIVIOUS = 2 };

//! LESS: feature < threshold → left. EQUAL/IN: matching values → right, all others → left.
enum class SplitCompare : uint8_t { LESS = 0, EQUAL = 1, IN = 2 };

//! How a numerical split recognizes missing values. NONE follows LightGBM's NaN-as-zero behavior.
enum class SplitMissingType : uint8_t { NAN_VALUE = 0, ZERO = 1, NONE = 2 };

//! How EQUAL/IN category membership casts continuous values before matching.
//! EXACT: value must equal a category bit-for-bit (reference trainer).
//! LIGHTGBM: trunc(value) must be in the set (vendor LightGBM categorical).
//! XGBOOST: trunc(value) must be in the set and value >= 0 (vendor XGBoost categorical).
enum class CategoryCast : uint8_t { EXACT = 0, LIGHTGBM = 1, XGBOOST = 2 };

//! Highest duckboost JSON format version this build can write/read.
static constexpr idx_t DUCKBOOST_FORMAT_VERSION = 2;

struct TreeNode {
	idx_t feature = 0;
	double threshold = 0;
	idx_t left = 0;
	idx_t right = 0;
	double value = 0;
	bool is_leaf = true;
	SplitCompare compare = SplitCompare::LESS;
	//! Sorted unique membership values for IN nodes.
	vector<double> categories;
	//! When the split recognizes a missing value, take left if true else right.
	bool default_left = true;
	SplitMissingType missing_type = SplitMissingType::NAN_VALUE;
	//! How EQUAL/IN nodes cast feature values before membership checks.
	CategoryCast category_cast = CategoryCast::EXACT;
	//! Loss reduction from this split (reference trainer); 0 for imports without stats.
	double gain = 0;
	//! Parent hessian mass covered by this split (reference trainer); 0 if unknown.
	double cover = 0;
};

struct BoostTree {
	vector<TreeNode> nodes;
};

//! Return true when a value follows a node's left branch.
bool NodeGoesLeft(const TreeNode &node, double value);

enum class CtrElementKind : uint8_t { CAT_FEATURE_VALUE = 0, FLOAT_FEATURE = 1, CAT_FEATURE_EXACT_VALUE = 2 };

//! One component of a CatBoost CTR combination hash.
struct CtrCombineElement {
	CtrElementKind kind = CtrElementKind::CAT_FEATURE_VALUE;
	idx_t feature_index = 0; // flat feature index
	double border_or_value = 0;
};

//! CatBoost OnlineCtr feature evaluated at predict time into a synthetic feature slot.
struct CtrFeatureSpec {
	idx_t feature_index = 0;
	string ctr_type = "Counter";
	double prior_numerator = 0;
	double prior_denominator = 1;
	double scale = 1;
	double shift = 0;
	int64_t counter_denominator = 0;
	//! Combination elements in CatBoost order (cat / float bin / one-hot).
	vector<CtrCombineElement> elements;
	//! Legacy/simple path: flat categorical indices only (used when elements empty).
	vector<idx_t> cat_feature_indices;
	//! Counter: hash → count. Borders: hash → (failures, successes) packed as pair in parallel maps.
	vector<uint64_t> hash_keys;
	vector<int64_t> hash_values;     // Counter counts, or Borders failures
	vector<int64_t> hash_values_alt; // Borders successes (empty for Counter)
};

struct BoostModel {
	idx_t duckboost_version = 1;
	BoostBackend backend = BoostBackend::REFERENCE;
	BoostTask task = BoostTask::REGRESSION;
	RegressionLoss loss = RegressionLoss::SQUARED_ERROR;
	double objective_alpha = 0.5;
	double base_score = 0;
	//! Per-class biases for multiclass; empty means use base_score for every class.
	vector<double> base_scores;
	double learning_rate = 0.1;
	idx_t n_features = 0;
	//! Number of caller-supplied features before synthetic CTR slots.
	idx_t n_raw_features = 0;
	//! 1 for regression/binary; >= 2 for multiclass.
	idx_t n_classes = 1;
	vector<string> feature_names;
	//! For multiclass: trees laid out as [round][class] → index round * n_classes + class.
	vector<BoostTree> trees;
	vector<CtrFeatureSpec> ctr_features;

	//! Lowest format version that can represent this model (1 or 2).
	idx_t RequiredFormatVersion() const;
	string ToJSON() const;
	static BoostModel FromJSON(const string &json);

	double ClassBias(idx_t class_idx) const;
	vector<double> MaterializeFeatures(const vector<double> &features) const;
	double EvalTree(const BoostTree &tree, const vector<double> &features) const;
	double PredictRaw(const vector<double> &features) const;
	vector<double> PredictRawMulti(const vector<double> &features) const;
	//! Regression/binary probability, or multiclass argmax class index.
	double Predict(const vector<double> &features) const;
	vector<double> PredictProba(const vector<double> &features) const;
};

//! Parse a complete, finite real option, including individual class weights.
double ParseTrainingReal(const string &key, const string &value);

struct TrainOptions {
	//! Shared DuckDB scheduler of the calling aggregate; standalone fits run serially.
	TaskScheduler *scheduler = nullptr;
	BoostBackend backend = BoostBackend::REFERENCE;
	BoostTask task = BoostTask::REGRESSION;
	RegressionLoss loss = RegressionLoss::SQUARED_ERROR;
	double objective_alpha = 0.5;
	bool objective_alpha_set = false;
	idx_t n_estimators = 10;
	idx_t max_depth = 3;
	bool max_depth_set = false;
	GrowthPolicy growth_policy = GrowthPolicy::DEPTHWISE;
	bool growth_policy_set = false;
	idx_t max_leaves = 31;
	bool max_leaves_set = false;
	double learning_rate = 0.1;
	idx_t min_samples_leaf = 1;
	//! Min sum of hessians in a child (XGBoost min_child_weight). 0 = disabled beyond min_samples_leaf.
	double min_child_weight = 0.0;
	idx_t max_bins = 256;
	//! L2 regularization on leaf weights (0 preserves historical unregularized behavior).
	double reg_lambda = 0.0;
	//! L1 regularization on leaf weights.
	double reg_alpha = 0.0;
	//! Minimum loss reduction required to make a split (XGBoost gamma).
	double min_split_gain = 0.0;
	//! Row subsample ratio per tree in (0, 1].
	double subsample = 1.0;
	//! Column subsample ratio per tree in (0, 1].
	double colsample_bytree = 1.0;
	//! Hold out this fraction of rows for early stopping (0 = disabled).
	double validation_fraction = 0.0;
	//! True when the caller set validation_fraction / valid_fraction in the options MAP.
	bool validation_fraction_set = false;
	//! Stop if validation metric does not improve for this many rounds (0 = disabled).
	idx_t early_stopping_rounds = 0;
	uint64_t seed = 0;
	//! Multiclass only. 0 means max(label) + 1.
	idx_t n_classes = 0;
	//! "balanced" or comma-separated per-class multipliers; empty = none.
	string class_weight;
	vector<string> feature_names;
	//! Comma-separated feature names or zero-based indices; reference backend only.
	vector<string> categorical_features;

	static TrainOptions FromMap(const unordered_map<string, string> &options);
};

//! Class count for a multiclass train; labels must be integer class indices in [0, n_classes).
idx_t ResolveClassCount(const vector<double> &y, const TrainOptions &options, const vector<idx_t> &train_rows);

struct EvalOptions {
	//! auto | rmse | mae | pinball | expectile | accuracy | logloss | brier_score |
	//! roc_auc_ovr | roc_auc_ovo
	string metric = "auto";
	static EvalOptions FromMap(const unordered_map<string, string> &options);
};

struct SqlExportOptions {
	bool separate_trees = true;
	string prediction_alias = "prediction";
	//! Comma-separated column names (or "*") to keep alongside the prediction.
	string keep_columns;
	//! Emit per-class probability columns (binary/multiclass only).
	bool proba = false;
	static SqlExportOptions FromMap(const unordered_map<string, string> &options);
};

//! Options for duckboost_importance (tidy / vip-style feature ranking).
struct ImportanceOptions {
	//! Column that feeds the normalized `importance` score: gain | cover | frequency.
	string metric = "gain";
	//! Divide `importance` by the column sum so values add to 1 (default true).
	bool normalize = true;
	//! Emit unused features with zeros (default true).
	bool include_unused = true;
	//! Sort key: importance | gain | cover | frequency | name | index.
	string sort = "importance";
	static ImportanceOptions FromMap(const unordered_map<string, string> &options);
};

struct FeatureImportance {
	string variable;
	idx_t feature_index = 0;
	double gain = 0;
	double cover = 0;
	idx_t frequency = 0;
	double importance = 0;
};

//! Aggregate split gain / cover / frequency per feature.
vector<FeatureImportance> ComputeFeatureImportance(const BoostModel &model, const ImportanceOptions &options = {});

string BackendToString(BoostBackend backend);
BoostBackend BackendFromString(const string &name);
string TaskToString(BoostTask task);
BoostTask TaskFromString(const string &name);
string RegressionLossToString(RegressionLoss loss);
RegressionLoss RegressionLossFromString(const string &name);

bool BackendTrainingSupported(BoostBackend backend);
string BackendCapabilityNote(BoostBackend backend);

//! Partition rows into train / validation for early stopping.
//! When is_validation is non-empty it must match n_rows. Any true row marks an external validation
//! set (cannot combine with validation_fraction). An all-false mask is ignored so callers such as
//! duckboost_fit can default the argument. Otherwise a random hold-out uses validation_fraction
//! (defaulting to 0.2 when early_stopping_rounds > 0 and the fraction was unset).
void ResolveTrainValidRows(idx_t n_rows, const TrainOptions &options, const vector<bool> &is_validation,
                           vector<idx_t> &train_rows, vector<idx_t> &valid_rows);

struct TrainingRows {
	vector<idx_t> train_rows;
	vector<idx_t> valid_rows;
};

//! Fit with the split already used for learning preprocessing statistics.
BoostModel TrainModel(const vector<double> &y, const vector<vector<double>> &x, const TrainOptions &options,
                      const vector<double> &weights, const TrainingRows &split);

//! weights empty ⇒ unit weights. is_validation empty ⇒ optional random hold-out via options.
BoostModel TrainModel(const vector<double> &y, const vector<vector<double>> &x, const TrainOptions &options,
                      const vector<double> &weights = {}, const vector<bool> &is_validation = {});
double EvaluateClassificationRow(const BoostModel &model, double y, const vector<double> &features,
                                 const string &metric);
double EvaluateModel(const BoostModel &model, const vector<double> &y, const vector<vector<double>> &x,
                     const EvalOptions &options);
//! Raw score expression for a single-output ensemble over already prepared feature columns.
string ExportScoreExpression(const BoostModel &model, const vector<string> &columns);
string ExportModelSQL(const BoostModel &model, const string &table_name, const vector<string> &feature_columns,
                      const SqlExportOptions &options);

} // namespace duckboost
} // namespace duckdb
