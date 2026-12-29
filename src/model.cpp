#include "duckboost/model.hpp"
#include "duckboost/json_util.hpp"
#include "duckboost/native_train.hpp"

#include "duckdb/common/case_insensitive_map.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/string_util.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace duckdb {
namespace duckboost {

namespace {

constexpr double LIGHTGBM_ZERO_THRESHOLD = static_cast<double>(1e-35f);

bool CategoryMatches(const TreeNode &node, double value) {
	double casted = value;
	if (node.category_cast == CategoryCast::LIGHTGBM) {
		casted = std::trunc(value);
	} else if (node.category_cast == CategoryCast::XGBOOST) {
		if (value < 0.0) {
			return false;
		}
		casted = std::trunc(value);
	}
	if (node.compare == SplitCompare::EQUAL) {
		return casted == node.threshold;
	}
	return std::binary_search(node.categories.begin(), node.categories.end(), casted);
}

string CategoryMembershipSQL(const TreeNode &node, const string &feature) {
	string membership_value = feature;
	if (node.category_cast == CategoryCast::LIGHTGBM || node.category_cast == CategoryCast::XGBOOST) {
		membership_value = "trunc(" + feature + ")";
	}
	string membership;
	if (node.compare == SplitCompare::EQUAL) {
		membership = membership_value + " = " + FormatDoubleSQL(node.threshold);
	} else if (node.categories.empty()) {
		membership = "false";
	} else {
		std::ostringstream categories;
		for (idx_t i = 0; i < node.categories.size(); i++) {
			if (i > 0) {
				categories << ',';
			}
			categories << FormatDoubleSQL(node.categories[i]);
		}
		membership = membership_value + " IN (" + categories.str() + ")";
	}
	if (node.category_cast == CategoryCast::XGBOOST) {
		membership = "(" + feature + " >= 0 AND " + membership + ")";
	}
	return membership;
}

} // namespace

bool NodeGoesLeft(const TreeNode &node, double value) {
	if (node.compare != SplitCompare::LESS && std::isnan(value)) {
		return node.default_left;
	}
	if (node.compare == SplitCompare::EQUAL || node.compare == SplitCompare::IN) {
		return !CategoryMatches(node, value);
	}
	if (node.missing_type == SplitMissingType::ZERO && (std::isnan(value) || value == 0.0)) {
		return node.default_left;
	}
	if (node.missing_type == SplitMissingType::NAN_VALUE && std::isnan(value)) {
		return node.default_left;
	}
	if (node.missing_type == SplitMissingType::NONE && std::isnan(value)) {
		value = 0.0;
	}
	return value < node.threshold;
}

namespace {

string QuoteIdent(const string &name) {
	return "\"" + StringUtil::Replace(name, "\"", "\"\"") + "\"";
}

string TreeToSQL(const BoostTree &tree, const vector<string> &feature_columns, idx_t node_idx, BoostBackend backend) {
	if (node_idx >= tree.nodes.size()) {
		throw InvalidInputException("duckboost: invalid tree node index in SQL export");
	}
	auto &node = tree.nodes[node_idx];
	if (node.is_leaf) {
		return FormatDoubleSQL(node.value);
	}
	if (node.feature >= feature_columns.size()) {
		throw InvalidInputException("duckboost: feature index out of range in SQL export");
	}
	auto feature = QuoteIdent(feature_columns[node.feature]);
	// Truncation already maps tiny categorical values to zero.
	if (backend == BoostBackend::LIGHTGBM &&
	    (node.compare == SplitCompare::LESS || node.category_cast != CategoryCast::LIGHTGBM)) {
		// Match the DOUBLE input to predict, including the signed integer minima where abs(INT) overflows.
		feature = "(CASE WHEN abs(" + feature + "::DOUBLE) <= " + FormatDoubleSQL(LIGHTGBM_ZERO_THRESHOLD) +
		          " THEN 0e0 ELSE " + feature + " END)";
	}
	auto missing = feature + " IS NULL OR isnan(" + feature + ")";
	bool missing_left = node.default_left;
	string comparison;
	if (node.compare == SplitCompare::LESS) {
		comparison = feature + " < " + FormatDoubleSQL(node.threshold);
		if (node.missing_type == SplitMissingType::ZERO) {
			missing += " OR " + feature + " = 0";
		} else if (node.missing_type == SplitMissingType::NONE) {
			missing_left = 0.0 < node.threshold;
		}
	} else {
		comparison = "NOT (" + CategoryMembershipSQL(node, feature) + ")";
	}
	const auto goes_left =
	    missing_left ? "(" + missing + ") OR (" + comparison + ")" : "NOT (" + missing + ") AND (" + comparison + ")";
	return "CASE WHEN " + goes_left + " THEN " + TreeToSQL(tree, feature_columns, node.left, backend) + " ELSE " +
	       TreeToSQL(tree, feature_columns, node.right, backend) + " END";
}

static constexpr uint64_t CTR_MAGIC_MULT = 0x4906ba494954cb65ULL;

uint64_t FeatureHashU64(double value) {
	// CatBoost passes CityHash as signed/unsigned 32-bit; preserve bit pattern via int32.
	auto as_i = static_cast<int64_t>(std::llround(value));
	return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(as_i)));
}

uint64_t CtrElementValue(const CtrCombineElement &element, const vector<double> &features) {
	if (element.feature_index >= features.size()) {
		throw InvalidInputException("duckboost: CTR combination feature index out of range");
	}
	switch (element.kind) {
	case CtrElementKind::CAT_FEATURE_VALUE:
		return FeatureHashU64(features[element.feature_index]);
	case CtrElementKind::FLOAT_FEATURE:
		// CatBoost combination float bin: feature >= border → 1 else 0.
		return features[element.feature_index] >= element.border_or_value ? 1 : 0;
	case CtrElementKind::CAT_FEATURE_EXACT_VALUE:
		return features[element.feature_index] == element.border_or_value ? 1 : 0;
	default:
		throw InvalidInputException("duckboost: unknown CTR combination element kind");
	}
}

uint64_t CombineCtrHash(const CtrFeatureSpec &ctr, const vector<double> &features) {
	uint64_t hash = 0;
	if (!ctr.elements.empty()) {
		for (auto &element : ctr.elements) {
			auto value = CtrElementValue(element, features);
			hash = CTR_MAGIC_MULT * (hash + CTR_MAGIC_MULT * value);
		}
		return hash;
	}
	for (auto idx : ctr.cat_feature_indices) {
		if (idx >= features.size()) {
			throw InvalidInputException("duckboost: CTR cat feature index out of range");
		}
		auto value = FeatureHashU64(features[idx]);
		hash = CTR_MAGIC_MULT * (hash + CTR_MAGIC_MULT * value);
	}
	return hash;
}

double CtrValueFromCounts(const CtrFeatureSpec &ctr, int64_t count_or_failures, int64_t successes) {
	auto type = StringUtil::Lower(ctr.ctr_type);
	if (type == "counter" || type == "featurefreq" || type == "freq") {
		auto denom = static_cast<double>(ctr.counter_denominator) + ctr.prior_denominator;
		if (denom == 0) {
			return ctr.shift;
		}
		return ctr.shift + ctr.scale * ((ctr.prior_numerator + static_cast<double>(count_or_failures)) / denom);
	}
	if (type == "borders" || type == "buckets" || type == "border") {
		auto denom = ctr.prior_numerator + static_cast<double>(successes) + ctr.prior_denominator +
		             static_cast<double>(count_or_failures);
		if (denom == 0) {
			return ctr.shift;
		}
		return ctr.shift + ctr.scale * ((ctr.prior_numerator + static_cast<double>(successes)) / denom);
	}
	throw NotImplementedException("duckboost: unsupported CTR type '%s'", ctr.ctr_type);
}

double EvaluateCtrValue(const CtrFeatureSpec &ctr, const vector<double> &features) {
	auto key = CombineCtrHash(ctr, features);
	unordered_map<uint64_t, idx_t> lookup;
	lookup.reserve(ctr.hash_keys.size());
	for (idx_t i = 0; i < ctr.hash_keys.size(); i++) {
		lookup[ctr.hash_keys[i]] = i;
	}
	auto it = lookup.find(key);
	int64_t primary = 0;
	int64_t secondary = 0;
	if (it != lookup.end()) {
		primary = ctr.hash_values[it->second];
		if (it->second < ctr.hash_values_alt.size()) {
			secondary = ctr.hash_values_alt[it->second];
		}
	}
	return CtrValueFromCounts(ctr, primary, secondary);
}

string CtrElementKindToString(CtrElementKind kind) {
	switch (kind) {
	case CtrElementKind::FLOAT_FEATURE:
		return "float_feature";
	case CtrElementKind::CAT_FEATURE_EXACT_VALUE:
		return "cat_feature_exact_value";
	case CtrElementKind::CAT_FEATURE_VALUE:
	default:
		return "cat_feature_value";
	}
}

CtrElementKind CtrElementKindFromString(const string &name) {
	auto lower = StringUtil::Lower(name);
	if (lower == "float_feature") {
		return CtrElementKind::FLOAT_FEATURE;
	}
	if (lower == "cat_feature_exact_value") {
		return CtrElementKind::CAT_FEATURE_EXACT_VALUE;
	}
	if (lower == "cat_feature_value") {
		return CtrElementKind::CAT_FEATURE_VALUE;
	}
	throw InvalidInputException("duckboost: unknown CTR combination_element '%s'", name);
}

string SqlCtrElementValueExpr(const CtrCombineElement &element, const vector<string> &feature_columns) {
	if (element.feature_index >= feature_columns.size()) {
		throw InvalidInputException("duckboost: CTR SQL export missing feature column for index %llu",
		                            (unsigned long long)element.feature_index);
	}
	auto feature = QuoteIdent(feature_columns[element.feature_index]);
	switch (element.kind) {
	case CtrElementKind::CAT_FEATURE_VALUE:
		// Keep the low 32 bits like FeatureHashU64. A SQL unsigned cast rejects negative hashes.
		return "(round(" + feature + ")::BIGINT & 4294967295::BIGINT)::UHUGEINT";
	case CtrElementKind::FLOAT_FEATURE:
		return "(CASE WHEN " + feature + " >= " + FormatDoubleSQL(element.border_or_value) +
		       " THEN 1::UHUGEINT ELSE 0::UHUGEINT END)";
	case CtrElementKind::CAT_FEATURE_EXACT_VALUE:
		return "(CASE WHEN " + feature + " = " + FormatDoubleSQL(element.border_or_value) +
		       " THEN 1::UHUGEINT ELSE 0::UHUGEINT END)";
	default:
		throw InvalidInputException("duckboost: unknown CTR combination element in SQL export");
	}
}

string SqlCombineCtrHashExpr(const CtrFeatureSpec &ctr, const vector<string> &feature_columns) {
	const string magic = std::to_string(CTR_MAGIC_MULT) + "::UHUGEINT";
	const string mod = "18446744073709551616::UHUGEINT";
	string hash = "0::UHUGEINT";
	auto append_value = [&](const string &value_expr) {
		hash = "((" + magic + " * ((" + hash + " + ((" + magic + " * (" + value_expr + ")) % " + mod + ")) % " + mod +
		       ")) % " + mod + ")";
	};
	if (!ctr.elements.empty()) {
		for (auto &element : ctr.elements) {
			append_value(SqlCtrElementValueExpr(element, feature_columns));
		}
	} else {
		for (auto idx : ctr.cat_feature_indices) {
			CtrCombineElement element;
			element.kind = CtrElementKind::CAT_FEATURE_VALUE;
			element.feature_index = idx;
			append_value(SqlCtrElementValueExpr(element, feature_columns));
		}
	}
	return "CAST(" + hash + " AS UBIGINT)";
}

string SqlCtrValueExpr(const CtrFeatureSpec &ctr, const vector<string> &feature_columns) {
	auto hash_expr = SqlCombineCtrHashExpr(ctr, feature_columns);
	double default_value = CtrValueFromCounts(ctr, 0, 0);
	if (ctr.hash_keys.empty()) {
		return FormatDoubleSQL(default_value);
	}
	string expr = "CASE " + hash_expr;
	for (idx_t i = 0; i < ctr.hash_keys.size(); i++) {
		int64_t secondary = i < ctr.hash_values_alt.size() ? ctr.hash_values_alt[i] : 0;
		auto value = CtrValueFromCounts(ctr, ctr.hash_values[i], secondary);
		expr += " WHEN " + std::to_string(ctr.hash_keys[i]) + "::UBIGINT THEN " + FormatDoubleSQL(value);
	}
	expr += " ELSE " + FormatDoubleSQL(default_value) + " END";
	return expr;
}

double Sigmoid(double x) {
	return 1.0 / (1.0 + std::exp(-x));
}

} // namespace

string BackendToString(BoostBackend backend) {
	switch (backend) {
	case BoostBackend::REFERENCE:
		return "reference";
	case BoostBackend::XGBOOST:
		return "xgboost";
	case BoostBackend::LIGHTGBM:
		return "lightgbm";
	case BoostBackend::CATBOOST:
		return "catboost";
	default:
		return "unknown";
	}
}

BoostBackend BackendFromString(const string &name) {
	auto lower = StringUtil::Lower(name);
	// "native" is the preferred public name; "reference" remains the JSON wire value and a
	// stable alias so existing models and docs keep working.
	if (lower == "native" || lower == "reference" || lower == "duckboost" || lower == "gbdt") {
		return BoostBackend::REFERENCE;
	}
	if (lower == "xgboost" || lower == "xgb") {
		return BoostBackend::XGBOOST;
	}
	if (lower == "lightgbm" || lower == "lgbm" || lower == "lgb") {
		return BoostBackend::LIGHTGBM;
	}
	if (lower == "catboost" || lower == "cb") {
		return BoostBackend::CATBOOST;
	}
	throw InvalidInputException(
	    "duckboost: unknown backend '%s' (expected native/reference, xgboost, lightgbm, or catboost)", name);
}

string TaskToString(BoostTask task) {
	switch (task) {
	case BoostTask::BINARY:
		return "binary";
	case BoostTask::MULTICLASS:
		return "multiclass";
	case BoostTask::REGRESSION:
	default:
		return "regression";
	}
}

BoostTask TaskFromString(const string &name) {
	auto lower = StringUtil::Lower(name);
	if (lower == "regression" || lower == "regressor" || lower == "mse") {
		return BoostTask::REGRESSION;
	}
	if (lower == "binary" || lower == "classification" || lower == "logistic" || lower == "binomial") {
		return BoostTask::BINARY;
	}
	if (lower == "multiclass" || lower == "multi_class" || lower == "multi-class" || lower == "softmax") {
		return BoostTask::MULTICLASS;
	}
	throw InvalidInputException("duckboost: unknown task '%s' (expected regression, binary, or multiclass)", name);
}

string RegressionLossToString(RegressionLoss loss) {
	switch (loss) {
	case RegressionLoss::ABSOLUTE_ERROR:
		return "absolute_error";
	case RegressionLoss::QUANTILE:
		return "quantile";
	case RegressionLoss::EXPECTILE:
		return "expectile";
	case RegressionLoss::SQUARED_ERROR:
	default:
		return "squared_error";
	}
}

RegressionLoss RegressionLossFromString(const string &name) {
	auto lower = StringUtil::Lower(name);
	if (lower == "squared_error" || lower == "l2" || lower == "mse" || lower == "reg:squarederror") {
		return RegressionLoss::SQUARED_ERROR;
	}
	if (lower == "absolute_error" || lower == "mae" || lower == "l1" || lower == "regression_l1" ||
	    lower == "reg:absoluteerror") {
		return RegressionLoss::ABSOLUTE_ERROR;
	}
	if (lower == "quantile" || lower == "pinball" || lower == "reg:quantileerror") {
		return RegressionLoss::QUANTILE;
	}
	if (lower == "expectile") {
		return RegressionLoss::EXPECTILE;
	}
	throw InvalidInputException("duckboost: unknown regression objective '%s' "
	                            "(expected squared_error, absolute_error, quantile, or expectile)",
	                            name);
}

static GrowthPolicy GrowthPolicyFromString(const string &name) {
	auto lower = StringUtil::Lower(name);
	if (lower == "depthwise" || lower == "depth_wise" || lower == "levelwise") {
		return GrowthPolicy::DEPTHWISE;
	}
	if (lower == "lossguide" || lower == "leafwise" || lower == "leaf_wise" || lower == "best_first") {
		return GrowthPolicy::LOSSGUIDE;
	}
	if (lower == "oblivious" || lower == "symmetric" || lower == "depthwise_oblivious") {
		return GrowthPolicy::OBLIVIOUS;
	}
	throw InvalidInputException("duckboost: unknown growth policy '%s' (expected depthwise, lossguide, or oblivious)",
	                            name);
}

bool BackendTrainingSupported(BoostBackend backend) {
	if (backend == BoostBackend::REFERENCE) {
		return true;
	}
	return NativeTrainerLinked(backend);
}

string BackendCapabilityNote(BoostBackend backend) {
	switch (backend) {
	case BoostBackend::REFERENCE:
		return "in-process native histogram GBDT (backend aliases: native, reference; train/predict/evaluate/to_sql)";
	case BoostBackend::XGBOOST:
		if (NativeTrainerLinked(backend)) {
			return "native train via XGBoost C API (dump→import); also duckboost_import dump_model JSON";
		}
		if (NativeTrainerCompiled(backend)) {
			return "import dump_model JSON via duckboost_import; native train compiled as stub";
		}
		return "import dump_model JSON via duckboost_import; native train requires DUCKBOOST_WITH_XGBOOST";
	case BoostBackend::LIGHTGBM:
		if (NativeTrainerLinked(backend)) {
			return "native train via LightGBM C API (dump→import); also duckboost_import save_model text";
		}
		if (NativeTrainerCompiled(backend)) {
			return "import save_model text via duckboost_import; native train compiled as stub";
		}
		return "import save_model text via duckboost_import; native train requires DUCKBOOST_WITH_LIGHTGBM";
	case BoostBackend::CATBOOST:
		if (NativeTrainerCompiled(backend)) {
			return "import save_model JSON via duckboost_import; no public CatBoost train C API (use dump import)";
		}
		return "import save_model JSON via duckboost_import; native train requires dump import (no public C API)";
	default:
		return "unknown";
	}
}

static uint64_t ParseTrainingInteger(const string &key, string text,
                                     uint64_t limit = std::numeric_limits<int32_t>::max()) {
	StringUtil::Trim(text);
	// stoull accepts a leading minus and wraps it to an unsigned value.
	uint64_t result;
	auto end = text.data() + text.size();
	auto parsed = std::from_chars(text.data(), end, result);
	if (parsed.ec != std::errc() || parsed.ptr != end || result > limit) {
		throw InvalidInputException("duckboost: %s must be a non-negative integer up to %llu, got '%s'", key,
		                            (unsigned long long)limit, text);
	}
	return result;
}

double ParseTrainingReal(const string &key, const string &value) {
	auto text = value;
	StringUtil::Trim(text);
	char *end = nullptr;
	errno = 0;
	auto result = std::strtod(text.c_str(), &end);
	if (errno == ERANGE || text.empty() || end != text.c_str() + text.size() || !std::isfinite(result) ||
	    text.find_first_not_of("0123456789.eE+-") != string::npos) {
		throw InvalidInputException("duckboost: %s must be a finite number, got '%s'", key, value);
	}
	return result;
}

TrainOptions TrainOptions::FromMap(const unordered_map<string, string> &options) {
	TrainOptions result;
	string max_leaves_key = "max_leaves";
	for (auto &entry : options) {
		auto key = StringUtil::Lower(entry.first);
		auto &value = entry.second;
		if (key == "backend") {
			result.backend = BackendFromString(value);
		} else if (key == "task") {
			result.task = TaskFromString(value);
		} else if (key == "objective" || key == "loss") {
			// Legacy objective values (binary/multiclass/regression) remain task aliases.
			auto lower = StringUtil::Lower(value);
			if (lower == "binary:logistic" || lower == "binary_logistic") {
				throw InvalidInputException(
				    "duckboost: unknown objective '%s'; did you mean objective='binary'? "
				    "supported: squared_error, absolute_error, quantile, expectile, binary, multiclass, regression",
				    value);
			}
			if (lower == "poisson" || lower == "tweedie" || lower == "gamma" || lower == "lambdarank" ||
			    lower == "rank_xendcg" || lower.find("rank") != string::npos) {
				throw InvalidInputException("duckboost: objective '%s' is not supported", value);
			}
			try {
				result.loss = RegressionLossFromString(value);
			} catch (const InvalidInputException &) {
				try {
					result.task = TaskFromString(value);
				} catch (const InvalidInputException &) {
					throw InvalidInputException(
					    "duckboost: unknown objective '%s'; supported: squared_error, absolute_error, quantile, "
					    "expectile, binary, multiclass, regression",
					    value);
				}
			}
		} else if (key == "quantile_alpha" || key == "expectile_alpha" || key == "tau") {
			result.objective_alpha = ParseTrainingReal(key, value);
			result.objective_alpha_set = true;
		} else if (key == "n_estimators" || key == "num_boost_round" || key == "iterations") {
			result.n_estimators = ParseTrainingInteger(key, value);
		} else if (key == "max_depth" || key == "depth") {
			result.max_depth = ParseTrainingInteger(key, value);
			result.max_depth_set = true;
		} else if (key == "growth_policy" || key == "grow_policy") {
			result.growth_policy = GrowthPolicyFromString(value);
			result.growth_policy_set = true;
		} else if (key == "max_leaves" || key == "num_leaves" || key == "max_leaf_nodes") {
			result.max_leaves = ParseTrainingInteger(key, value);
			result.max_leaves_set = true;
			max_leaves_key = entry.first;
		} else if (key == "learning_rate" || key == "eta" || key == "lr") {
			result.learning_rate = ParseTrainingReal(key, value);
		} else if (key == "min_samples_leaf" || key == "min_data_in_leaf") {
			result.min_samples_leaf = ParseTrainingInteger(key, value);
		} else if (key == "min_child_weight") {
			result.min_child_weight = ParseTrainingReal(key, value);
		} else if (key == "max_bins") {
			result.max_bins = ParseTrainingInteger(key, value);
		} else if (key == "reg_lambda" || key == "lambda" || key == "lambda_l2") {
			result.reg_lambda = ParseTrainingReal(key, value);
		} else if (key == "reg_alpha" || key == "alpha" || key == "lambda_l1") {
			result.reg_alpha = ParseTrainingReal(key, value);
		} else if (key == "min_split_gain" || key == "gamma") {
			result.min_split_gain = ParseTrainingReal(key, value);
		} else if (key == "subsample" || key == "bagging_fraction") {
			result.subsample = ParseTrainingReal(key, value);
		} else if (key == "colsample_bytree" || key == "colsample" || key == "feature_fraction") {
			result.colsample_bytree = ParseTrainingReal(key, value);
		} else if (key == "validation_fraction" || key == "valid_fraction") {
			result.validation_fraction = ParseTrainingReal(key, value);
			result.validation_fraction_set = true;
		} else if (key == "early_stopping_rounds" || key == "early_stopping") {
			result.early_stopping_rounds = ParseTrainingInteger(key, value);
		} else if (key == "seed" || key == "random_seed") {
			result.seed = ParseTrainingInteger(key, value, std::numeric_limits<uint64_t>::max());
		} else if (key == "n_classes" || key == "num_class" || key == "num_classes") {
			result.n_classes = ParseTrainingInteger(key, value);
			if (result.n_classes < 2) {
				throw InvalidInputException("duckboost: n_classes must be >= 2");
			}
		} else if (key == "class_weight" || key == "class_weights") {
			result.class_weight = value;
		} else if (key == "feature_names") {
			result.feature_names = StringUtil::Split(value, ',');
			for (auto &name : result.feature_names) {
				StringUtil::Trim(name);
			}
		} else if (key == "categorical_features" || key == "cat_features" || key == "categorical_feature") {
			result.categorical_features = StringUtil::Split(value, ',');
			for (auto &feature : result.categorical_features) {
				StringUtil::Trim(feature);
			}
		} else {
			throw InvalidInputException("duckboost: unknown train option '%s'", entry.first);
		}
	}
	if (result.n_estimators == 0) {
		throw InvalidInputException("duckboost: n_estimators must be > 0");
	}
	if (result.min_samples_leaf == 0) {
		throw InvalidInputException("duckboost: min_samples_leaf must be > 0");
	}
	if (result.backend == BoostBackend::XGBOOST && (result.growth_policy_set || result.max_leaves_set)) {
		throw NotImplementedException(
		    "duckboost: growth_policy and max_leaves are not supported by the xgboost backend "
		    "(use backend='lightgbm' or 'reference')");
	}
	if (result.backend == BoostBackend::CATBOOST && (result.growth_policy_set || result.max_leaves_set)) {
		throw NotImplementedException(
		    "duckboost: growth_policy and max_leaves are not supported by the catboost backend");
	}
	if (result.growth_policy == GrowthPolicy::OBLIVIOUS && result.backend != BoostBackend::REFERENCE) {
		throw NotImplementedException("duckboost: growth_policy='oblivious' requires backend='reference'");
	}
	if (result.growth_policy == GrowthPolicy::LOSSGUIDE) {
		if (!result.max_depth_set) {
			result.max_depth = 0;
		}
		if (result.max_leaves < 2) {
			throw InvalidInputException("duckboost: max_leaves must be >= 2");
		}
	} else {
		if (result.max_depth == 0) {
			throw InvalidInputException(
			    "duckboost: max_depth=0 (unlimited) is only supported with growth_policy=lossguide");
		}
		if (result.max_leaves_set) {
			throw InvalidInputException("duckboost: %s=%llu requires growth_policy='lossguide' "
			                            "(depthwise/oblivious growth is bounded by max_depth)",
			                            max_leaves_key, (unsigned long long)result.max_leaves);
		}
	}
	if (!(result.learning_rate > 0)) {
		throw InvalidInputException("duckboost: learning_rate must be > 0");
	}
	if (!(result.min_child_weight >= 0)) {
		throw InvalidInputException("duckboost: min_child_weight must be >= 0");
	}
	if (!(result.reg_lambda >= 0) || !(result.reg_alpha >= 0) || !(result.min_split_gain >= 0)) {
		throw InvalidInputException("duckboost: reg_lambda, reg_alpha, and min_split_gain must be >= 0");
	}
	if (!(result.subsample > 0 && result.subsample <= 1.0)) {
		throw InvalidInputException("duckboost: subsample must be in (0, 1]");
	}
	if (!(result.colsample_bytree > 0 && result.colsample_bytree <= 1.0)) {
		throw InvalidInputException("duckboost: colsample_bytree must be in (0, 1]");
	}
	if (!(result.validation_fraction >= 0 && result.validation_fraction < 1.0)) {
		throw InvalidInputException("duckboost: validation_fraction must be in [0, 1)");
	}
	if (result.max_bins == 0) {
		throw InvalidInputException("duckboost: max_bins must be > 0");
	}
	if (result.loss != RegressionLoss::SQUARED_ERROR && result.task != BoostTask::REGRESSION) {
		throw InvalidInputException("duckboost: objective '%s' requires task=regression",
		                            RegressionLossToString(result.loss));
	}
	if (result.objective_alpha_set && result.loss != RegressionLoss::QUANTILE &&
	    result.loss != RegressionLoss::EXPECTILE) {
		throw InvalidInputException("duckboost: quantile_alpha/expectile_alpha/tau is only valid with quantile or "
		                            "expectile objectives");
	}
	if ((result.loss == RegressionLoss::QUANTILE || result.loss == RegressionLoss::EXPECTILE) &&
	    (!(result.objective_alpha > 0 && result.objective_alpha < 1) || !std::isfinite(result.objective_alpha))) {
		throw InvalidInputException("duckboost: objective alpha must be in (0, 1)");
	}
	return result;
}

void ResolveTrainValidRows(idx_t n_rows, const TrainOptions &options, const vector<bool> &is_validation,
                           vector<idx_t> &train_rows, vector<idx_t> &valid_rows) {
	train_rows.clear();
	valid_rows.clear();
	if (!is_validation.empty()) {
		if (is_validation.size() != n_rows) {
			throw InvalidInputException("duckboost: is_validation count (%llu) must match row count (%llu)",
			                            (unsigned long long)is_validation.size(), (unsigned long long)n_rows);
		}
		train_rows.reserve(n_rows);
		valid_rows.reserve(n_rows);
		for (idx_t i = 0; i < n_rows; i++) {
			if (is_validation[i]) {
				valid_rows.push_back(i);
			} else {
				train_rows.push_back(i);
			}
		}
		if (!valid_rows.empty()) {
			// External validation mask in use — cannot also set a random hold-out fraction.
			if (options.validation_fraction_set) {
				throw InvalidInputException(
				    "duckboost: cannot combine is_validation with validation_fraction (omit validation_fraction when "
				    "passing an external validation mask)");
			}
			if (train_rows.empty()) {
				throw InvalidInputException(
				    "duckboost: is_validation marked every row as validation; need at least one training row");
			}
			return;
		}
		// All-false mask (e.g. duckboost_fit default): fall through to validation_fraction.
		train_rows.clear();
	}

	train_rows.resize(n_rows);
	std::iota(train_rows.begin(), train_rows.end(), 0);
	double fraction = options.validation_fraction;
	if (options.early_stopping_rounds > 0 && !options.validation_fraction_set && fraction == 0) {
		fraction = 0.2;
	}
	if (options.early_stopping_rounds == 0 || n_rows < 4 || fraction <= 0) {
		return;
	}
	vector<idx_t> shuffled = train_rows;
	uint64_t state = options.seed ? options.seed : 1;
	auto next = [&]() {
		state = state * 6364136223846793005ULL + 1;
		return state;
	};
	for (idx_t i = 0; i < shuffled.size(); i++) {
		idx_t j = i + static_cast<idx_t>(next() % (shuffled.size() - i));
		std::swap(shuffled[i], shuffled[j]);
	}
	idx_t valid_n = MaxValue<idx_t>(1, static_cast<idx_t>(std::floor(fraction * static_cast<double>(n_rows))));
	valid_n = MinValue<idx_t>(valid_n, n_rows - 1);
	valid_rows.assign(shuffled.begin(), shuffled.begin() + valid_n);
	train_rows.assign(shuffled.begin() + valid_n, shuffled.end());
	std::sort(train_rows.begin(), train_rows.end());
	std::sort(valid_rows.begin(), valid_rows.end());
}

EvalOptions EvalOptions::FromMap(const unordered_map<string, string> &options) {
	EvalOptions result;
	result.metric = "auto";
	for (auto &entry : options) {
		auto key = StringUtil::Lower(entry.first);
		if (key == "metric") {
			result.metric = StringUtil::Lower(entry.second);
		} else {
			throw InvalidInputException("duckboost: unknown evaluate option '%s'", entry.first);
		}
	}
	return result;
}

SqlExportOptions SqlExportOptions::FromMap(const unordered_map<string, string> &options) {
	SqlExportOptions result;
	for (auto &entry : options) {
		auto key = StringUtil::Lower(entry.first);
		auto value = StringUtil::Lower(entry.second);
		if (key == "separate_trees") {
			if (value == "true" || value == "1" || value == "yes") {
				result.separate_trees = true;
			} else if (value == "false" || value == "0" || value == "no") {
				result.separate_trees = false;
			} else {
				throw InvalidInputException("duckboost: separate_trees must be true/false");
			}
		} else if (key == "prediction_alias" || key == "alias") {
			result.prediction_alias = entry.second;
		} else if (key == "keep_columns" || key == "keep" || key == "passthrough") {
			result.keep_columns = entry.second;
		} else if (key == "proba" || key == "probabilities" || key == "predict_proba") {
			if (value == "true" || value == "1" || value == "yes") {
				result.proba = true;
			} else if (value == "false" || value == "0" || value == "no") {
				result.proba = false;
			} else {
				throw InvalidInputException("duckboost: proba must be true/false");
			}
		} else {
			throw InvalidInputException("duckboost: unknown to_sql option '%s'", entry.first);
		}
	}
	return result;
}

static bool ParseBoolOption(const string &value, const char *name) {
	auto lower = StringUtil::Lower(value);
	if (lower == "true" || lower == "1" || lower == "yes") {
		return true;
	}
	if (lower == "false" || lower == "0" || lower == "no") {
		return false;
	}
	throw InvalidInputException("duckboost: %s must be true/false", name);
}

ImportanceOptions ImportanceOptions::FromMap(const unordered_map<string, string> &options) {
	ImportanceOptions result;
	for (auto &entry : options) {
		auto key = StringUtil::Lower(entry.first);
		auto value = StringUtil::Lower(entry.second);
		if (key == "metric") {
			if (value != "gain" && value != "cover" && value != "frequency" && value != "weight" && value != "count") {
				throw InvalidInputException("duckboost: importance metric must be gain, cover, or frequency (got '%s')",
				                            entry.second);
			}
			if (value == "weight" || value == "count") {
				value = "frequency";
			}
			result.metric = value;
		} else if (key == "normalize") {
			result.normalize = ParseBoolOption(entry.second, "normalize");
		} else if (key == "include_unused" || key == "include_zero" || key == "all_features") {
			result.include_unused = ParseBoolOption(entry.second, "include_unused");
		} else if (key == "sort" || key == "order_by") {
			if (value != "importance" && value != "gain" && value != "cover" && value != "frequency" &&
			    value != "weight" && value != "count" && value != "name" && value != "variable" && value != "index") {
				throw InvalidInputException(
				    "duckboost: importance sort must be importance, gain, cover, frequency, name, or index");
			}
			if (value == "weight" || value == "count") {
				value = "frequency";
			}
			if (value == "variable") {
				value = "name";
			}
			result.sort = value;
		} else {
			throw InvalidInputException("duckboost: unknown importance option '%s'", entry.first);
		}
	}
	return result;
}

static string FeatureNameAt(const BoostModel &model, idx_t feature_idx) {
	if (feature_idx < model.feature_names.size() && !model.feature_names[feature_idx].empty()) {
		return model.feature_names[feature_idx];
	}
	for (auto &ctr : model.ctr_features) {
		if (ctr.feature_index == feature_idx) {
			return "_duckboost_ctr_" + std::to_string(feature_idx);
		}
	}
	return "f" + std::to_string(feature_idx);
}

vector<FeatureImportance> ComputeFeatureImportance(const BoostModel &model, const ImportanceOptions &options) {
	const idx_t n_features = model.n_features > 0 ? model.n_features : model.feature_names.size();
	vector<FeatureImportance> rows(n_features);
	for (idx_t i = 0; i < n_features; i++) {
		rows[i].feature_index = i;
		rows[i].variable = FeatureNameAt(model, i);
	}
	idx_t max_seen = n_features;
	for (auto &tree : model.trees) {
		for (auto &node : tree.nodes) {
			if (node.is_leaf) {
				continue;
			}
			if (node.feature >= max_seen) {
				rows.resize(node.feature + 1);
				for (idx_t i = max_seen; i <= node.feature; i++) {
					rows[i].feature_index = i;
					rows[i].variable = FeatureNameAt(model, i);
				}
				max_seen = node.feature + 1;
			}
			rows[node.feature].gain += std::max(0.0, node.gain);
			rows[node.feature].cover += std::max(0.0, node.cover);
			rows[node.feature].frequency += 1;
		}
	}

	if (!options.include_unused) {
		vector<FeatureImportance> used;
		used.reserve(rows.size());
		for (auto &row : rows) {
			if (row.frequency > 0 || row.gain > 0 || row.cover > 0) {
				used.push_back(row);
			}
		}
		rows = std::move(used);
	}

	double total_gain = 0;
	double total_cover = 0;
	double total_frequency = 0;
	for (auto &row : rows) {
		total_gain += row.gain;
		total_cover += row.cover;
		total_frequency += static_cast<double>(row.frequency);
	}
	string effective_metric = options.metric;
	if (effective_metric == "gain" && total_gain <= 0) {
		effective_metric = "frequency";
	}

	auto metric_value = [&](const FeatureImportance &row) -> double {
		if (effective_metric == "cover") {
			return row.cover;
		}
		if (effective_metric == "frequency") {
			return static_cast<double>(row.frequency);
		}
		return row.gain;
	};
	double total = 0;
	if (effective_metric == "cover") {
		total = total_cover;
	} else if (effective_metric == "frequency") {
		total = total_frequency;
	} else {
		total = total_gain;
	}
	for (auto &row : rows) {
		auto value = metric_value(row);
		row.importance = options.normalize ? (total > 0 ? value / total : 0) : value;
	}

	std::sort(rows.begin(), rows.end(), [&](const FeatureImportance &a, const FeatureImportance &b) {
		int order = 0;
		if (options.sort == "gain") {
			order = (a.gain > b.gain) - (a.gain < b.gain);
		} else if (options.sort == "cover") {
			order = (a.cover > b.cover) - (a.cover < b.cover);
		} else if (options.sort == "frequency") {
			order = (a.frequency > b.frequency) - (a.frequency < b.frequency);
		} else if (options.sort == "name") {
			if (a.variable < b.variable) {
				order = 1;
			} else if (a.variable > b.variable) {
				order = -1;
			}
		} else if (options.sort == "index") {
			order = (a.feature_index < b.feature_index) - (a.feature_index > b.feature_index);
		} else {
			order = (a.importance > b.importance) - (a.importance < b.importance);
		}
		if (order != 0) {
			return order > 0;
		}
		if (a.feature_index != b.feature_index) {
			return a.feature_index < b.feature_index;
		}
		return a.variable < b.variable;
	});
	return rows;
}

string BoostModel::ToJSON() const {
	std::ostringstream out;
	const idx_t version = RequiredFormatVersion();
	out << "{\"duckboost_version\":" << version;
	out << ",\"backend\":\"" << EscapeJSON(BackendToString(backend)) << "\"";
	out << ",\"task\":\"" << EscapeJSON(TaskToString(task)) << "\"";
	if (loss != RegressionLoss::SQUARED_ERROR) {
		out << ",\"objective\":\"" << EscapeJSON(RegressionLossToString(loss)) << "\"";
		out << ",\"objective_alpha\":" << FormatDouble(objective_alpha);
	}
	out << ",\"base_score\":" << FormatDouble(base_score);
	if (!base_scores.empty()) {
		out << ",\"base_scores\":[";
		for (idx_t i = 0; i < base_scores.size(); i++) {
			if (i > 0) {
				out << ',';
			}
			out << FormatDouble(base_scores[i]);
		}
		out << ']';
	}
	out << ",\"learning_rate\":" << FormatDouble(learning_rate);
	out << ",\"n_features\":" << n_features;
	out << ",\"n_classes\":" << n_classes;
	out << ",\"feature_names\":[";
	for (idx_t i = 0; i < feature_names.size(); i++) {
		if (i > 0) {
			out << ',';
		}
		out << '"' << EscapeJSON(feature_names[i]) << '"';
	}
	out << "],\"trees\":[";
	for (idx_t t = 0; t < trees.size(); t++) {
		if (t > 0) {
			out << ',';
		}
		out << "{\"nodes\":[";
		auto &tree = trees[t];
		for (idx_t n = 0; n < tree.nodes.size(); n++) {
			if (n > 0) {
				out << ',';
			}
			auto &node = tree.nodes[n];
			out << "{\"is_leaf\":" << (node.is_leaf ? "true" : "false");
			out << ",\"feature\":" << node.feature;
			out << ",\"threshold\":" << FormatDouble(node.threshold);
			out << ",\"left\":" << node.left;
			out << ",\"right\":" << node.right;
			out << ",\"value\":" << FormatDouble(node.value);
			if (node.compare == SplitCompare::EQUAL) {
				out << ",\"compare\":\"equal\"";
			} else if (node.compare == SplitCompare::IN) {
				out << ",\"compare\":\"in\",\"categories\":[";
				for (idx_t i = 0; i < node.categories.size(); i++) {
					if (i > 0) {
						out << ',';
					}
					out << FormatDouble(node.categories[i]);
				}
				out << ']';
			}
			if (!node.is_leaf) {
				out << ",\"default_left\":" << (node.default_left ? "true" : "false");
				if (node.missing_type == SplitMissingType::ZERO) {
					out << ",\"missing_type\":\"zero\"";
				} else if (node.missing_type == SplitMissingType::NONE) {
					out << ",\"missing_type\":\"none\"";
				}
				if (node.gain > 0) {
					out << ",\"gain\":" << FormatDouble(node.gain);
				}
				if (node.cover > 0) {
					out << ",\"cover\":" << FormatDouble(node.cover);
				}
				if (node.category_cast == CategoryCast::LIGHTGBM) {
					out << ",\"category_cast\":\"lightgbm\"";
				} else if (node.category_cast == CategoryCast::XGBOOST) {
					out << ",\"category_cast\":\"xgboost\"";
				}
			}
			out << '}';
		}
		out << "]}";
	}
	out << ']';
	if (n_raw_features > 0 || !ctr_features.empty()) {
		out << ",\"n_raw_features\":" << (n_raw_features > 0 ? n_raw_features : n_features);
	}
	if (!ctr_features.empty()) {
		out << ",\"ctr_features\":[";
		for (idx_t c = 0; c < ctr_features.size(); c++) {
			if (c > 0) {
				out << ',';
			}
			auto &ctr = ctr_features[c];
			out << "{\"feature_index\":" << ctr.feature_index;
			out << ",\"ctr_type\":\"" << EscapeJSON(ctr.ctr_type) << "\"";
			out << ",\"prior_numerator\":" << FormatDouble(ctr.prior_numerator);
			out << ",\"prior_denominator\":" << FormatDouble(ctr.prior_denominator);
			out << ",\"scale\":" << FormatDouble(ctr.scale);
			out << ",\"shift\":" << FormatDouble(ctr.shift);
			out << ",\"counter_denominator\":" << ctr.counter_denominator;
			out << ",\"elements\":[";
			for (idx_t i = 0; i < ctr.elements.size(); i++) {
				if (i > 0) {
					out << ',';
				}
				auto &el = ctr.elements[i];
				out << "{\"kind\":\"" << EscapeJSON(CtrElementKindToString(el.kind)) << "\"";
				out << ",\"feature_index\":" << el.feature_index;
				out << ",\"border_or_value\":" << FormatDouble(el.border_or_value) << '}';
			}
			out << "],\"cat_feature_indices\":[";
			for (idx_t i = 0; i < ctr.cat_feature_indices.size(); i++) {
				if (i > 0) {
					out << ',';
				}
				out << ctr.cat_feature_indices[i];
			}
			out << "],\"hash_keys\":[";
			for (idx_t i = 0; i < ctr.hash_keys.size(); i++) {
				if (i > 0) {
					out << ',';
				}
				out << '"' << std::to_string(ctr.hash_keys[i]) << '"';
			}
			out << "],\"hash_values\":[";
			for (idx_t i = 0; i < ctr.hash_values.size(); i++) {
				if (i > 0) {
					out << ',';
				}
				out << ctr.hash_values[i];
			}
			out << "],\"hash_values_alt\":[";
			for (idx_t i = 0; i < ctr.hash_values_alt.size(); i++) {
				if (i > 0) {
					out << ',';
				}
				out << ctr.hash_values_alt[i];
			}
			out << "]}";
		}
		out << ']';
	}
	out << '}';
	return out.str();
}

idx_t BoostModel::RequiredFormatVersion() const {
	if (loss != RegressionLoss::SQUARED_ERROR) {
		return 2;
	}
	for (auto &tree : trees) {
		for (auto &node : tree.nodes) {
			if (node.compare == SplitCompare::IN) {
				return 2;
			}
			if (node.missing_type != SplitMissingType::NAN_VALUE) {
				return 2;
			}
			if (node.category_cast != CategoryCast::EXACT) {
				return 2;
			}
		}
	}
	return 1;
}

BoostModel BoostModel::FromJSON(const string &json) {
	JsonParser p(json);
	p.Expect('{');
	BoostModel model;
	bool first = true;
	bool version_seen = false;
	while (!p.TryConsume('}')) {
		if (!first) {
			p.Expect(',');
		}
		first = false;
		auto key = p.ParseString();
		p.Expect(':');
		if (key == "duckboost_version") {
			if (p.Peek() == '"') {
				throw InvalidInputException("duckboost: duckboost_version must be a positive integer");
			}
			auto raw_version = p.ParseNumber();
			if (!std::isfinite(raw_version) || raw_version <= 0 || std::floor(raw_version) != raw_version) {
				throw InvalidInputException("duckboost: duckboost_version must be a positive integer");
			}
			model.duckboost_version = static_cast<idx_t>(raw_version);
			version_seen = true;
			if (model.duckboost_version > DUCKBOOST_FORMAT_VERSION) {
				throw InvalidInputException(
				    "duckboost: model format version %llu is newer than this build supports (max %llu)",
				    (unsigned long long)model.duckboost_version, (unsigned long long)DUCKBOOST_FORMAT_VERSION);
			}
		} else if (key == "backend") {
			model.backend = BackendFromString(p.ParseString());
		} else if (key == "task") {
			model.task = TaskFromString(p.ParseString());
		} else if (key == "objective") {
			model.loss = RegressionLossFromString(p.ParseString());
		} else if (key == "objective_alpha") {
			model.objective_alpha = p.ParseNumber();
		} else if (key == "base_score") {
			model.base_score = p.ParseNumber();
		} else if (key == "base_scores") {
			p.Expect('[');
			bool first_score = true;
			while (!p.TryConsume(']')) {
				if (!first_score) {
					p.Expect(',');
				}
				first_score = false;
				model.base_scores.push_back(p.ParseNumber());
			}
		} else if (key == "learning_rate") {
			model.learning_rate = p.ParseNumber();
		} else if (key == "n_features") {
			model.n_features = static_cast<idx_t>(p.ParseNumber());
		} else if (key == "n_classes") {
			model.n_classes = static_cast<idx_t>(p.ParseNumber());
		} else if (key == "feature_names") {
			p.Expect('[');
			bool first_name = true;
			while (!p.TryConsume(']')) {
				if (!first_name) {
					p.Expect(',');
				}
				first_name = false;
				model.feature_names.push_back(p.ParseString());
			}
		} else if (key == "trees") {
			p.Expect('[');
			bool first_tree = true;
			while (!p.TryConsume(']')) {
				if (!first_tree) {
					p.Expect(',');
				}
				first_tree = false;
				p.Expect('{');
				BoostTree tree;
				bool first_field = true;
				while (!p.TryConsume('}')) {
					if (!first_field) {
						p.Expect(',');
					}
					first_field = false;
					auto tree_key = p.ParseString();
					p.Expect(':');
					if (tree_key != "nodes") {
						throw InvalidInputException("duckboost: unknown tree field '%s'", tree_key);
					}
					p.Expect('[');
					bool first_node = true;
					while (!p.TryConsume(']')) {
						if (!first_node) {
							p.Expect(',');
						}
						first_node = false;
						p.Expect('{');
						TreeNode node;
						bool first_node_field = true;
						bool categories_seen = false;
						bool category_cast_seen = false;
						while (!p.TryConsume('}')) {
							if (!first_node_field) {
								p.Expect(',');
							}
							first_node_field = false;
							auto node_key = p.ParseString();
							p.Expect(':');
							if (node_key == "is_leaf") {
								node.is_leaf = p.ParseBool();
							} else if (node_key == "feature") {
								node.feature = static_cast<idx_t>(p.ParseNumber());
							} else if (node_key == "threshold") {
								node.threshold = p.ParseNumber();
							} else if (node_key == "left") {
								node.left = static_cast<idx_t>(p.ParseNumber());
							} else if (node_key == "right") {
								node.right = static_cast<idx_t>(p.ParseNumber());
							} else if (node_key == "value") {
								node.value = p.ParseNumber();
							} else if (node_key == "compare") {
								auto cmp = StringUtil::Lower(p.ParseString());
								if (cmp == "less" || cmp == "lt" || cmp == "<") {
									node.compare = SplitCompare::LESS;
								} else if (cmp == "equal" || cmp == "eq" || cmp == "==") {
									node.compare = SplitCompare::EQUAL;
								} else if (cmp == "in" || cmp == "set") {
									node.compare = SplitCompare::IN;
								} else {
									throw InvalidInputException("duckboost: unknown split compare '%s'", cmp);
								}
							} else if (node_key == "categories") {
								categories_seen = true;
								p.Expect('[');
								bool first_category = true;
								while (!p.TryConsume(']')) {
									if (!first_category) {
										p.Expect(',');
									}
									first_category = false;
									node.categories.push_back(p.ParseNumber());
								}
							} else if (node_key == "default_left") {
								node.default_left = p.ParseBool();
							} else if (node_key == "missing_type") {
								auto missing = StringUtil::Lower(p.ParseString());
								if (missing == "nan") {
									node.missing_type = SplitMissingType::NAN_VALUE;
								} else if (missing == "zero") {
									node.missing_type = SplitMissingType::ZERO;
								} else if (missing == "none") {
									node.missing_type = SplitMissingType::NONE;
								} else {
									throw InvalidInputException("duckboost: unknown split missing_type '%s'", missing);
								}
							} else if (node_key == "category_cast") {
								category_cast_seen = true;
								auto cast = StringUtil::Lower(p.ParseString());
								if (cast == "exact") {
									node.category_cast = CategoryCast::EXACT;
								} else if (cast == "lightgbm") {
									node.category_cast = CategoryCast::LIGHTGBM;
								} else if (cast == "xgboost") {
									node.category_cast = CategoryCast::XGBOOST;
								} else {
									throw InvalidInputException("duckboost: unknown category_cast '%s'", cast);
								}
							} else if (node_key == "gain") {
								node.gain = p.ParseNumber();
							} else if (node_key == "cover") {
								node.cover = p.ParseNumber();
							} else {
								throw InvalidInputException("duckboost: unknown node field '%s'", node_key);
							}
						}
						if (categories_seen && node.compare != SplitCompare::IN) {
							throw InvalidInputException("duckboost: categories are only valid on compare=in nodes");
						}
						if (category_cast_seen && node.compare == SplitCompare::LESS) {
							throw InvalidInputException("duckboost: category_cast is only valid on equal/in nodes");
						}
						if (node.compare == SplitCompare::IN) {
							std::sort(node.categories.begin(), node.categories.end());
							node.categories.erase(std::unique(node.categories.begin(), node.categories.end()),
							                      node.categories.end());
						}
						tree.nodes.push_back(node);
					}
				}
				if (tree.nodes.empty()) {
					throw InvalidInputException("duckboost: tree has no nodes");
				}
				model.trees.push_back(std::move(tree));
			}
		} else if (key == "n_raw_features") {
			model.n_raw_features = static_cast<idx_t>(p.ParseNumber());
		} else if (key == "ctr_features") {
			p.Expect('[');
			bool first_ctr = true;
			while (!p.TryConsume(']')) {
				if (!first_ctr) {
					p.Expect(',');
				}
				first_ctr = false;
				p.Expect('{');
				CtrFeatureSpec ctr;
				bool first_field = true;
				while (!p.TryConsume('}')) {
					if (!first_field) {
						p.Expect(',');
					}
					first_field = false;
					auto ck = p.ParseString();
					p.Expect(':');
					if (ck == "feature_index") {
						ctr.feature_index = static_cast<idx_t>(p.ParseNumber());
					} else if (ck == "ctr_type") {
						ctr.ctr_type = p.ParseString();
					} else if (ck == "prior_numerator") {
						ctr.prior_numerator = p.ParseNumber();
					} else if (ck == "prior_denominator") {
						ctr.prior_denominator = p.ParseNumber();
					} else if (ck == "scale") {
						ctr.scale = p.ParseNumber();
					} else if (ck == "shift") {
						ctr.shift = p.ParseNumber();
					} else if (ck == "counter_denominator") {
						ctr.counter_denominator = static_cast<int64_t>(p.ParseNumber());
					} else if (ck == "elements") {
						p.Expect('[');
						bool first_el = true;
						while (!p.TryConsume(']')) {
							if (!first_el) {
								p.Expect(',');
							}
							first_el = false;
							p.Expect('{');
							CtrCombineElement element;
							bool first_efield = true;
							while (!p.TryConsume('}')) {
								if (!first_efield) {
									p.Expect(',');
								}
								first_efield = false;
								auto ek = p.ParseString();
								p.Expect(':');
								if (ek == "kind" || ek == "combination_element") {
									element.kind = CtrElementKindFromString(p.ParseString());
								} else if (ek == "feature_index") {
									element.feature_index = static_cast<idx_t>(p.ParseNumber());
								} else if (ek == "border_or_value" || ek == "border" || ek == "value") {
									element.border_or_value = p.ParseNumber();
								} else {
									p.SkipValue();
								}
							}
							ctr.elements.push_back(element);
						}
					} else if (ck == "cat_feature_indices") {
						p.Expect('[');
						bool first_idx = true;
						while (!p.TryConsume(']')) {
							if (!first_idx) {
								p.Expect(',');
							}
							first_idx = false;
							ctr.cat_feature_indices.push_back(static_cast<idx_t>(p.ParseNumber()));
						}
					} else if (ck == "hash_keys") {
						p.Expect('[');
						bool first_key = true;
						while (!p.TryConsume(']')) {
							if (!first_key) {
								p.Expect(',');
							}
							first_key = false;
							if (p.Peek() == '"') {
								ctr.hash_keys.push_back(std::stoull(p.ParseString()));
							} else {
								ctr.hash_keys.push_back(static_cast<uint64_t>(p.ParseNumber()));
							}
						}
					} else if (ck == "hash_values") {
						p.Expect('[');
						bool first_val = true;
						while (!p.TryConsume(']')) {
							if (!first_val) {
								p.Expect(',');
							}
							first_val = false;
							ctr.hash_values.push_back(static_cast<int64_t>(p.ParseNumber()));
						}
					} else if (ck == "hash_values_alt") {
						p.Expect('[');
						bool first_val = true;
						while (!p.TryConsume(']')) {
							if (!first_val) {
								p.Expect(',');
							}
							first_val = false;
							ctr.hash_values_alt.push_back(static_cast<int64_t>(p.ParseNumber()));
						}
					} else {
						p.SkipValue();
					}
				}
				model.ctr_features.push_back(std::move(ctr));
			}
		} else {
			p.SkipValue();
		}
	}
	if (!version_seen) {
		model.duckboost_version = 1;
	}
	if (model.duckboost_version > DUCKBOOST_FORMAT_VERSION) {
		throw InvalidInputException("duckboost: model format version %llu is newer than this build supports (max %llu)",
		                            (unsigned long long)model.duckboost_version,
		                            (unsigned long long)DUCKBOOST_FORMAT_VERSION);
	}
	if (model.n_features == 0 && !model.feature_names.empty()) {
		model.n_features = model.feature_names.size();
	}
	if (model.n_raw_features == 0) {
		model.n_raw_features = model.n_features;
	}
	if (model.task == BoostTask::MULTICLASS) {
		if (model.n_classes < 2) {
			model.n_classes = MaxValue<idx_t>(model.base_scores.size(), 2);
		}
	} else if (model.n_classes == 0) {
		model.n_classes = 1;
	}
	return model;
}

double BoostModel::ClassBias(idx_t class_idx) const {
	if (class_idx < base_scores.size()) {
		return base_scores[class_idx];
	}
	return base_score;
}

vector<double> BoostModel::MaterializeFeatures(const vector<double> &features) const {
	auto required_raw = n_raw_features > 0 ? n_raw_features : n_features;
	if (!ctr_features.empty()) {
		required_raw = n_raw_features > 0 ? n_raw_features : required_raw;
	}
	if (features.size() < required_raw) {
		throw InvalidInputException("duckboost: expected at least %llu features, got %llu",
		                            (unsigned long long)required_raw, (unsigned long long)features.size());
	}
	vector<double> materialized = features;
	if (materialized.size() < n_features) {
		materialized.resize(n_features, 0);
	}
	for (auto &ctr : ctr_features) {
		if (ctr.feature_index >= materialized.size()) {
			materialized.resize(ctr.feature_index + 1, 0);
		}
		materialized[ctr.feature_index] = EvaluateCtrValue(ctr, features);
	}
	// LightGBM zeroes |x| <= 1e-35f before traversal (kZeroThreshold). Compare in
	// double against the float32 literal promoted to double — casting the feature
	// to float32 first collapses distinct doubles around ±1e-35 onto the same bin.
	if (backend == BoostBackend::LIGHTGBM) {
		for (auto &value : materialized) {
			if (!std::isnan(value) && std::fabs(value) <= LIGHTGBM_ZERO_THRESHOLD) {
				value = 0.0;
			}
		}
	}
	return materialized;
}

double BoostModel::EvalTree(const BoostTree &tree, const vector<double> &features) const {
	idx_t node_idx = 0;
	while (true) {
		if (node_idx >= tree.nodes.size()) {
			throw InvalidInputException("duckboost: corrupt tree during prediction");
		}
		auto &node = tree.nodes[node_idx];
		if (node.is_leaf) {
			return node.value;
		}
		if (node.feature >= features.size()) {
			throw InvalidInputException("duckboost: feature index out of range during prediction");
		}
		node_idx = NodeGoesLeft(node, features[node.feature]) ? node.left : node.right;
	}
}

double BoostModel::PredictRaw(const vector<double> &features) const {
	if (task == BoostTask::MULTICLASS) {
		throw InvalidInputException("duckboost: PredictRaw is not defined for multiclass; use Predict / PredictProba");
	}
	auto feats = MaterializeFeatures(features);
	double score = ClassBias(0);
	for (auto &tree : trees) {
		score += learning_rate * EvalTree(tree, feats);
	}
	return score;
}

vector<double> BoostModel::PredictRawMulti(const vector<double> &features) const {
	auto feats = MaterializeFeatures(features);
	if (task != BoostTask::MULTICLASS) {
		double score = ClassBias(0);
		for (auto &tree : trees) {
			score += learning_rate * EvalTree(tree, feats);
		}
		return {score};
	}
	if (n_classes < 2) {
		throw InvalidInputException("duckboost: multiclass model requires n_classes >= 2");
	}
	if (trees.size() % n_classes != 0) {
		throw InvalidInputException("duckboost: multiclass tree count %llu is not divisible by n_classes %llu",
		                            (unsigned long long)trees.size(), (unsigned long long)n_classes);
	}
	vector<double> scores(n_classes);
	for (idx_t c = 0; c < n_classes; c++) {
		scores[c] = ClassBias(c);
	}
	const idx_t n_rounds = trees.size() / n_classes;
	for (idx_t round = 0; round < n_rounds; round++) {
		for (idx_t c = 0; c < n_classes; c++) {
			scores[c] += learning_rate * EvalTree(trees[round * n_classes + c], feats);
		}
	}
	return scores;
}

double BoostModel::Predict(const vector<double> &features) const {
	if (task == BoostTask::MULTICLASS) {
		auto scores = PredictRawMulti(features);
		idx_t best = 0;
		for (idx_t c = 1; c < scores.size(); c++) {
			if (scores[c] > scores[best]) {
				best = c;
			}
		}
		return static_cast<double>(best);
	}
	auto raw = PredictRaw(features);
	if (task == BoostTask::BINARY) {
		return Sigmoid(raw);
	}
	return raw;
}

vector<double> BoostModel::PredictProba(const vector<double> &features) const {
	if (task == BoostTask::REGRESSION) {
		return {Predict(features)};
	}
	if (task == BoostTask::BINARY) {
		auto p = Predict(features);
		return {1.0 - p, p};
	}
	auto scores = PredictRawMulti(features);
	double max_score = scores[0];
	for (idx_t i = 1; i < scores.size(); i++) {
		max_score = MaxValue(max_score, scores[i]);
	}
	vector<double> proba(scores.size());
	double sum = 0;
	for (idx_t i = 0; i < scores.size(); i++) {
		proba[i] = std::exp(scores[i] - max_score);
		sum += proba[i];
	}
	if (sum > 0) {
		for (auto &p : proba) {
			p /= sum;
		}
	}
	return proba;
}

string ExportScoreExpression(const BoostModel &model, const vector<string> &columns) {
	string expr = FormatDoubleSQL(model.ClassBias(0));
	for (auto &tree : model.trees) {
		expr +=
		    " + " + FormatDoubleSQL(model.learning_rate) + " * (" + TreeToSQL(tree, columns, 0, model.backend) + ")";
	}
	return expr;
}

string ExportModelSQL(const BoostModel &model, const string &table_name, const vector<string> &feature_columns,
                      const SqlExportOptions &options) {
	if (table_name.empty()) {
		throw InvalidInputException("duckboost: table_name must not be empty");
	}
	if (options.proba && model.task == BoostTask::REGRESSION) {
		throw InvalidInputException("duckboost: proba requires a binary or multiclass model");
	}
	vector<string> raw_columns = feature_columns;
	if (raw_columns.empty()) {
		raw_columns = model.feature_names;
	}
	const idx_t required_raw = model.n_raw_features > 0 ? model.n_raw_features : model.n_features;
	if (raw_columns.size() < required_raw) {
		throw InvalidInputException("duckboost: need %llu feature column names for SQL export",
		                            (unsigned long long)required_raw);
	}

	if (feature_columns.empty()) {
		// Older models can contain duplicate names (e.g. sanitized dummy levels).
		// Explicit positional mappings may intentionally use the same column twice.
		case_insensitive_set_t seen;
		for (idx_t i = 0; i < required_raw; i++) {
			if (raw_columns[i].empty() || !seen.insert(raw_columns[i]).second) {
				throw InvalidInputException("duckboost: ambiguous default feature name '%s'; supply feature_columns "
				                            "in training order",
				                            raw_columns[i]);
			}
		}
	}

	auto keep = options.keep_columns;
	StringUtil::Trim(keep);
	const bool keep_all = keep == "*";
	const idx_t n_proba = options.proba ? (model.task == BoostTask::BINARY ? 2 : model.n_classes) : 0;
	case_insensitive_set_t outputs = {options.prediction_alias};
	for (idx_t c = 0; c < n_proba; c++) {
		auto name = "proba_" + std::to_string(c);
		if (!outputs.insert(name).second) {
			throw InvalidInputException("duckboost: prediction alias collides with %s", name);
		}
	}
	string passthrough;
	if (!options.keep_columns.empty() && !keep_all) {
		for (auto name : StringUtil::Split(options.keep_columns, ',')) {
			StringUtil::Trim(name);
			if (name.empty() || !outputs.insert(name).second) {
				throw InvalidInputException("duckboost: invalid or duplicate keep_columns name '%s'", name);
			}
			if (StringUtil::StartsWith(StringUtil::Lower(name), "__duckboost_")) {
				throw InvalidInputException("duckboost: keep_columns cannot use reserved prefix __duckboost_");
			}
			passthrough += QuoteIdent(name) + ", ";
		}
	}

	// A wildcard's columns are only known when the exported query is bound.
	// Carry them in one struct, separate from all generated scores and features.
	string source_prefix = passthrough;
	if (keep_all) {
		source_prefix = "struct_pack(*COLUMNS(*)) AS __duckboost_row, ";
		passthrough = "__duckboost_row, ";
	}
	auto alias = QuoteIdent(keep_all ? "__duckboost_prediction" : options.prediction_alias);
	auto finish = [&](string sql) -> string {
		if (!keep_all) {
			return sql;
		}
		// struct_concat rejects duplicate fields instead of silently renaming a
		// new prediction when the input already contains a column with that name.
		string fields = QuoteIdent(options.prediction_alias) + " := s.__duckboost_prediction";
		for (idx_t c = 0; c < n_proba; c++) {
			auto name = "proba_" + std::to_string(c);
			fields += ", " + name + " := s." + name;
		}
		return "SELECT unnest(struct_concat(s.__duckboost_row, struct_pack(" + fields + "))) FROM (" + sql + ") AS s";
	};

	vector<string> columns = raw_columns;
	string from_sql = QuoteIdent(table_name);
	if (!model.ctr_features.empty()) {
		// Project only the inputs under private names so even a source column
		// named like a synthetic CTR cannot shadow it or leak into the output.
		if (required_raw > model.n_features) {
			throw InvalidInputException("duckboost: invalid CTR raw feature count in SQL export");
		}
		columns.resize(model.n_features);
		std::ostringstream src;
		src << "(SELECT " << source_prefix;
		for (idx_t i = 0; i < required_raw; i++) {
			columns[i] = "__duckboost_feature_" + std::to_string(i);
			src << QuoteIdent(raw_columns[i]) << " AS " << QuoteIdent(columns[i]) << ", ";
		}
		for (idx_t i = 0; i < model.ctr_features.size(); i++) {
			auto &ctr = model.ctr_features[i];
			if (ctr.feature_index < required_raw || ctr.feature_index >= columns.size()) {
				throw InvalidInputException("duckboost: invalid CTR feature index in SQL export");
			}
			columns[ctr.feature_index] = "__duckboost_ctr_" + std::to_string(ctr.feature_index);
			if (i > 0) {
				src << ", ";
			}
			src << "(" << SqlCtrValueExpr(ctr, raw_columns) << ") AS " << QuoteIdent(columns[ctr.feature_index]);
		}
		src << " FROM " << from_sql << ") AS " << QuoteIdent("_duckboost_src");
		from_sql = src.str();
		source_prefix = passthrough;
	}

	if (model.task == BoostTask::MULTICLASS) {
		if (model.n_classes < 2 || model.trees.size() % model.n_classes != 0) {
			throw InvalidInputException("duckboost: invalid multiclass model for SQL export");
		}
		const idx_t n_rounds = model.trees.size() / model.n_classes;
		std::ostringstream inner;
		inner << "SELECT " << source_prefix;
		vector<string> score_names;
		for (idx_t c = 0; c < model.n_classes; c++) {
			if (c > 0) {
				inner << ", ";
			}
			string expr = FormatDoubleSQL(model.ClassBias(c));
			for (idx_t round = 0; round < n_rounds; round++) {
				expr += " + " + FormatDoubleSQL(model.learning_rate) + " * (" +
				        TreeToSQL(model.trees[round * model.n_classes + c], columns, 0, model.backend) + ")";
			}
			auto score_name = "__duckboost_score_" + std::to_string(c);
			score_names.push_back(score_name);
			inner << "(" << expr << ") AS " << QuoteIdent(score_name);
		}
		inner << " FROM " << from_sql;

		string argmax = "0";
		for (idx_t c = 1; c < model.n_classes; c++) {
			string cond;
			for (idx_t prev = 0; prev < c; prev++) {
				if (prev > 0) {
					cond += " AND ";
				}
				cond += QuoteIdent(score_names[c]) + " > " + QuoteIdent(score_names[prev]);
			}
			argmax = "CASE WHEN " + cond + " THEN " + std::to_string(c) + " ELSE " + argmax + " END";
		}

		std::ostringstream result;
		result << "SELECT " << passthrough << "(" << argmax << ") AS " << alias;
		if (options.proba) {
			string max_expr = QuoteIdent(score_names[0]);
			for (idx_t c = 1; c < score_names.size(); c++) {
				max_expr = "greatest(" + max_expr + ", " + QuoteIdent(score_names[c]) + ")";
			}
			string sum_expr;
			for (idx_t c = 0; c < score_names.size(); c++) {
				if (c > 0) {
					sum_expr += " + ";
				}
				sum_expr += "exp(" + QuoteIdent(score_names[c]) + " - " + max_expr + ")";
			}
			for (idx_t c = 0; c < score_names.size(); c++) {
				result << ", (exp(" << QuoteIdent(score_names[c]) << " - " << max_expr << ") / (" << sum_expr
				       << ")) AS " << QuoteIdent("proba_" + std::to_string(c));
			}
		}
		result << " FROM (" << inner.str() << ") AS " << QuoteIdent("_duckboost_scores");
		return finish(result.str());
	}

	auto emit_binary_proba = [&](std::ostringstream &result, const string &prob_expr) {
		result << ", (1.0 - (" << prob_expr << ")) AS " << QuoteIdent("proba_0");
		result << ", (" << prob_expr << ") AS " << QuoteIdent("proba_1");
	};

	if (!options.separate_trees) {
		auto expr = ExportScoreExpression(model, columns);
		if (model.task == BoostTask::BINARY) {
			expr = "1.0 / (1.0 + EXP(-(" + expr + ")))";
		}
		std::ostringstream result;
		if (options.proba) {
			// Evaluate the tree expression once for both class probabilities.
			auto probability = QuoteIdent("__duckboost_probability");
			result << "SELECT " << passthrough << probability << " AS " << alias;
			emit_binary_proba(result, probability);
			result << " FROM (SELECT " << source_prefix << "(" << expr << ") AS " << probability
			       << " FROM (SELECT * FROM " << from_sql << ") AS __duckboost_src) AS __duckboost_score";
		} else {
			result << "SELECT " << source_prefix << "(" << expr << ") AS " << alias << " FROM " << from_sql;
		}
		return finish(result.str());
	}

	std::ostringstream inner;
	inner << "SELECT " << source_prefix;
	vector<string> tree_names;
	for (idx_t t = 0; t < model.trees.size(); t++) {
		if (t > 0) {
			inner << ", ";
		}
		auto tree_name = "__duckboost_tree_" + std::to_string(t);
		tree_names.push_back(tree_name);
		inner << "(" << TreeToSQL(model.trees[t], columns, 0, model.backend) << ") AS " << QuoteIdent(tree_name);
	}
	if (model.trees.empty()) {
		inner << FormatDoubleSQL(model.ClassBias(0)) << " AS " << QuoteIdent("__duckboost_base");
	} else {
		inner << ", " << FormatDoubleSQL(model.ClassBias(0)) << " AS " << QuoteIdent("__duckboost_base");
	}
	inner << " FROM " << from_sql;

	string sum_expr = QuoteIdent("__duckboost_base");
	for (idx_t t = 0; t < tree_names.size(); t++) {
		sum_expr += " + " + FormatDoubleSQL(model.learning_rate) + " * " + QuoteIdent(tree_names[t]);
	}
	string pred_expr = sum_expr;
	if (model.task == BoostTask::BINARY) {
		pred_expr = "1.0 / (1.0 + EXP(-(" + sum_expr + ")))";
	}

	std::ostringstream result;
	result << "SELECT " << passthrough << "(" << pred_expr << ") AS " << alias;
	if (options.proba) {
		emit_binary_proba(result, pred_expr);
	}
	result << " FROM (" << inner.str() << ") AS " << QuoteIdent("_duckboost_trees");
	return finish(result.str());
}

} // namespace duckboost
} // namespace duckdb
