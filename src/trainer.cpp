#include "duckboost/model.hpp"
#include "duckboost/native_train.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/numeric_utils.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/parallel/task_executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <variant>

namespace duckdb {
namespace duckboost {

namespace {

struct GradStat {
	double g = 0;
	double h = 0;

	void Add(double gg, double hh) {
		g += gg;
		h += hh;
	}

	void Add(const GradStat &other) {
		g += other.g;
		h += other.h;
	}

	GradStat Without(const GradStat &other) const {
		return {g - other.g, h - other.h};
	}
};

struct SplitCandidate {
	idx_t feature = 0;
	double threshold = 0;
	double gain = -std::numeric_limits<double>::infinity();
	SplitCompare compare = SplitCompare::LESS;
	bool default_left = true;
	//! Membership set for IN splits (sorted unique); empty for LESS/EQUAL.
	vector<double> categories;
};

struct FeatureBinning {
	//! Upper bounds of bins 0 .. n-2; bin n-1 is everything above the last bound.
	vector<double> thresholds;
	bool categorical = false;
	//! Even one observed value needs a present bin and a missing bin.
	bool has_missing = false;

	bool NeedsHistogram() const {
		return !thresholds.empty() || has_missing;
	}
};

using BinColumn = std::variant<vector<uint8_t>, vector<uint16_t>, vector<uint32_t>, vector<uint64_t>>;

struct SimpleRng {
	uint64_t state;

	explicit SimpleRng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {
	}

	uint64_t Next() {
		state = state * 6364136223846793005ULL + 1;
		return state;
	}

	idx_t Bounded(idx_t n) {
		if (n <= 1) {
			return 0;
		}
		return static_cast<idx_t>(Next() % n);
	}
};

bool IsMissing(double value) {
	return std::isnan(value);
}

double SoftThreshold(double g, double alpha) {
	if (g > alpha) {
		return g - alpha;
	}
	if (g < -alpha) {
		return g + alpha;
	}
	return 0;
}

double LeafWeight(const GradStat &stat, const TrainOptions &options) {
	if (stat.h <= 0) {
		return 0;
	}
	return -SoftThreshold(stat.g, options.reg_alpha) / (stat.h + options.reg_lambda);
}

double LeafScore(const GradStat &stat, const TrainOptions &options) {
	auto g = SoftThreshold(stat.g, options.reg_alpha);
	return (g * g) / (stat.h + options.reg_lambda);
}

double SplitGain(const GradStat &left, const GradStat &right, const GradStat &parent, const TrainOptions &options) {
	return 0.5 * (LeafScore(left, options) + LeafScore(right, options) - LeafScore(parent, options)) -
	       options.min_split_gain;
}

GradStat SumStats(const vector<double> &gradients, const vector<double> &hessians, const vector<idx_t> &rows) {
	GradStat sum;
	for (auto row : rows) {
		sum.Add(gradients[row], hessians[row]);
	}
	return sum;
}

//! For the strict-less split, a separating threshold must be in (lower, upper].
double SeparatingMidpoint(double lower, double upper) {
	const double mid = (lower < 0) == (upper < 0) ? lower + (upper - lower) * 0.5 : lower * 0.5 + upper * 0.5;
	return mid > lower && mid <= upper ? mid : upper;
}

vector<double> CandidateThresholds(const vector<double> &values, idx_t max_bins) {
	vector<double> thresholds;
	if (values.size() <= 1) {
		return thresholds;
	}
	// Retain every boundary on low-cardinality features, regardless of frequency.
	for (idx_t i = 1; i < values.size(); i++) {
		if (values[i - 1] != values[i]) {
			thresholds.push_back(SeparatingMidpoint(values[i - 1], values[i]));
			if (thresholds.size() > max_bins) {
				break;
			}
		}
	}
	if (thresholds.size() <= max_bins) {
		return thresholds;
	}
	thresholds.clear();
	// Rank observations, then advance past the whole tie before taking a midpoint.
	idx_t next = 0;
	for (idx_t b = 1; b <= max_bins; b++) {
		const double q = static_cast<double>(b) / static_cast<double>(max_bins + 1);
		const idx_t rank = static_cast<idx_t>(q * static_cast<double>(values.size() - 1));
		if (rank < next) {
			continue;
		}
		next = std::upper_bound(values.begin() + rank, values.end(), values[rank]) - values.begin();
		if (next == values.size()) {
			// A large tie at the maximum still needs a boundary on its lower side.
			auto first = std::lower_bound(values.begin(), values.end(), values.back()) - values.begin();
			auto cut = SeparatingMidpoint(values[first - 1], values[first]);
			if (thresholds.empty() || thresholds.back() != cut) {
				thresholds.push_back(cut);
			}
			break;
		}
		thresholds.push_back(SeparatingMidpoint(values[rank], values[next]));
	}
	return thresholds;
}

vector<FeatureBinning> BuildFeatureBinnings(const vector<vector<double>> &x, const vector<idx_t> &rows,
                                            const vector<bool> &categorical_features, idx_t max_bins) {
	const idx_t n_features = x.empty() ? 0 : x[0].size();
	vector<FeatureBinning> binnings(n_features);
	for (idx_t f = 0; f < n_features; f++) {
		if (categorical_features[f]) {
			binnings[f].categorical = true;
			continue;
		}
		vector<double> values;
		values.reserve(rows.size());
		for (auto row : rows) {
			auto value = x[row][f];
			if (!IsMissing(value)) {
				values.push_back(value);
			}
		}
		std::sort(values.begin(), values.end());
		binnings[f].thresholds = CandidateThresholds(values, max_bins);
		binnings[f].has_missing = !values.empty() && values.size() < rows.size();
	}
	return binnings;
}

template <typename ID>
vector<ID> PackColumn(const vector<vector<double>> &x, idx_t feature, const vector<double> &thresholds) {
	vector<ID> ids;
	ids.reserve(x.size());
	const auto missing = static_cast<ID>(thresholds.size() + 1);
	for (const auto &row : x) {
		const auto value = row[feature];
		const auto bin =
		    IsMissing(value)
		        ? missing
		        : static_cast<ID>(std::upper_bound(thresholds.begin(), thresholds.end(), value) - thresholds.begin());
		ids.push_back(bin);
	}
	return ids;
}

vector<BinColumn> AssignFeatureBins(const vector<vector<double>> &x, const vector<FeatureBinning> &binnings) {
	vector<BinColumn> columns(binnings.size());
	for (idx_t f = 0; f < binnings.size(); f++) {
		const auto &thresholds = binnings[f].thresholds;
		if (!binnings[f].NeedsHistogram()) {
			continue;
		}
		// IDs 0..thresholds.size() are present bins. The last ID is reserved for missing.
		const idx_t missing = thresholds.size() + 1;
		if (missing <= UINT8_MAX) {
			columns[f] = PackColumn<uint8_t>(x, f, thresholds);
		} else if (missing <= UINT16_MAX) {
			columns[f] = PackColumn<uint16_t>(x, f, thresholds);
		} else if (missing <= UINT32_MAX) {
			columns[f] = PackColumn<uint32_t>(x, f, thresholds);
		} else {
			columns[f] = PackColumn<uint64_t>(x, f, thresholds);
		}
	}
	return columns;
}

struct HistogramEntry {
	GradStat stat;
	idx_t count = 0;
};

using Histograms = vector<vector<HistogramEntry>>;

//! With a positive weight floor, parent - prefix can round a child across the
//! boundary in either direction. Sum present bins from the other end instead.
vector<GradStat> PresentSuffix(const vector<HistogramEntry> &hist) {
	vector<GradStat> suffix(hist.size() - 1);
	GradStat tail;
	for (idx_t i = suffix.size(); i > 0; --i) {
		tail.Add(hist[i - 1].stat);
		suffix[i - 1] = tail;
	}
	return suffix;
}

//! Each task owns a disjoint range of feature positions. The caller participates in the scheduler.
class FeatureBlockTask : public BaseExecutorTask {
public:
	FeatureBlockTask(TaskExecutor &executor, const std::function<void(idx_t)> &scan, idx_t begin, idx_t end)
	    : BaseExecutorTask(executor), scan(scan), begin(begin), end(end) {
	}
	void ExecuteTask() override {
		for (idx_t i = begin; i < end; i++) {
			scan(i);
		}
	}

private:
	const std::function<void(idx_t)> &scan;
	idx_t begin;
	idx_t end;
};

//! A tree uses the same sampled feature set and derivatives at every node.
struct TreeHistograms {
	const vector<BinColumn> &columns;
	const vector<FeatureBinning> &binnings;
	const vector<double> &gradients;
	const vector<double> &hessians;
	const vector<idx_t> &features;
	const TrainOptions &options;

	void ScanFeatures(idx_t row_count, const std::function<void(idx_t)> &scan) const {
		// Amortize task creation on small leaves and respect the database-wide worker budget.
		const idx_t work_blocks = row_count * features.size() / 32768;
		const idx_t n = features.size();
		const idx_t blocks = options.scheduler && work_blocks > 1
		                         ? MinValue(n, MinValue(work_blocks, options.scheduler->NumberOfThreads()))
		                         : 1;
		if (blocks <= 1) {
			for (idx_t i = 0; i < n; i++) {
				scan(i);
			}
			return;
		}
		TaskExecutor executor(*options.scheduler);
		vector<unique_ptr<BaseExecutorTask>> tasks;
		for (idx_t i = 0; i < blocks; i++) {
			tasks.push_back(make_uniq<FeatureBlockTask>(executor, scan, n * i / blocks, n * (i + 1) / blocks));
		}
		executor.ScheduleTasks(std::move(tasks));
		executor.WorkOnTasks();
	}

	Histograms Build(const vector<idx_t> &rows) const {
		Histograms result(binnings.size());
		ScanFeatures(rows.size(), [&](idx_t i) {
			const auto f = features[i];
			const auto &thresholds = binnings[f].thresholds;
			if (!binnings[f].NeedsHistogram()) {
				return;
			}
			auto &hist = result[f];
			hist.resize(thresholds.size() + 2);
			std::visit(
			    [&](const auto &ids) {
				    for (auto row : rows) {
					    auto &bin = hist[ids[row]];
					    bin.stat.Add(gradients[row], hessians[row]);
					    bin.count++;
				    }
			    },
			    columns[f]);
		});
		return result;
	}

	void Children(Histograms parent, const vector<idx_t> &left_rows, const vector<idx_t> &right_rows, Histograms &left,
	              Histograms &right) const {
		// Sibling subtraction has the same cancellation risk as subtracting a bin prefix.
		if (options.min_child_weight > 0) {
			left = Build(left_rows);
			right = Build(right_rows);
			return;
		}
		const bool scan_left = left_rows.size() <= right_rows.size();
		auto &small = scan_left ? left : right;
		auto &large = scan_left ? right : left;
		small = Build(scan_left ? left_rows : right_rows);
		for (auto f : features) {
			for (idx_t b = 0; b < parent[f].size(); b++) {
				auto &bin = parent[f][b];
				bin.count -= small[f][b].count;
				bin.stat = bin.count ? bin.stat.Without(small[f][b].stat) : GradStat {};
			}
		}
		large = std::move(parent);
	}
};

bool ChildFeasible(const GradStat &stat, idx_t row_count, const TrainOptions &options) {
	return row_count >= options.min_samples_leaf && stat.h >= options.min_child_weight;
}

void ConsiderSplit(SplitCandidate &best, idx_t feature, double threshold, SplitCompare compare, bool default_left,
                   const GradStat &left, const GradStat &right, const GradStat &parent, idx_t left_rows,
                   idx_t right_rows, const TrainOptions &options) {
	if (!ChildFeasible(left, left_rows, options) || !ChildFeasible(right, right_rows, options)) {
		return;
	}
	auto gain = SplitGain(left, right, parent, options);
	if (std::isfinite(gain) && gain > best.gain) {
		best.gain = gain;
		best.feature = feature;
		best.threshold = threshold;
		best.compare = compare;
		best.default_left = default_left;
		best.categories.clear();
	}
}

//! An empty IN set matches no observed value. Only NULL/NaN follow the right branch.
//! This represents missingness exactly using the existing v2 model and SQL semantics.
void ConsiderMissingSplit(SplitCandidate &best, idx_t feature, const GradStat &present, const GradStat &missing,
                          idx_t missing_count, idx_t present_count, const GradStat &parent,
                          const TrainOptions &options) {
	if (missing_count && present_count) {
		ConsiderSplit(best, feature, 0, SplitCompare::IN, false, present, missing, parent, present_count, missing_count,
		              options);
	}
}

//! Order categories by local target statistic (g/h) and scan contiguous partitions — CatBoost/LightGBM style.
void FindBestCategoricalSplit(SplitCandidate &best, idx_t feature, const vector<vector<double>> &x,
                              const vector<double> &gradients, const vector<double> &hessians,
                              const vector<idx_t> &rows, const GradStat &parent, const TrainOptions &options,
                              bool include_missing_split = true) {
	struct CatStat {
		double category = 0;
		GradStat stat;
		idx_t count = 0;
	};
	unordered_map<double, CatStat> by_category;
	GradStat missing_stat;
	idx_t missing_count = 0;
	idx_t present_count = 0;
	for (auto row : rows) {
		auto value = x[row][feature];
		if (IsMissing(value)) {
			missing_stat.Add(gradients[row], hessians[row]);
			missing_count++;
			continue;
		}
		auto &entry = by_category[value];
		entry.category = value;
		entry.stat.Add(gradients[row], hessians[row]);
		entry.count++;
		present_count++;
	}
	if (by_category.size() < 2) {
		if (include_missing_split && present_count) {
			ConsiderMissingSplit(best, feature, by_category.begin()->second.stat, missing_stat, missing_count,
			                     present_count, parent, options);
		}
		return;
	}
	vector<CatStat> ordered;
	ordered.reserve(by_category.size());
	for (auto &entry : by_category) {
		ordered.push_back(entry.second);
	}
	std::sort(ordered.begin(), ordered.end(), [](const CatStat &a, const CatStat &b) {
		double ta = a.stat.g / MaxValue(a.stat.h, 1e-12);
		double tb = b.stat.g / MaxValue(b.stat.h, 1e-12);
		if (ta != tb) {
			return ta < tb;
		}
		return a.category < b.category;
	});

	// Accumulate both directions once. Subtracting a large prefix from the total
	// would lose precision for small suffixes. Build membership only for the winner.
	vector<GradStat> suffix(ordered.size());
	GradStat tail;
	for (idx_t i = ordered.size(); i > 0; --i) {
		tail.Add(ordered[i - 1].stat);
		suffix[i - 1] = tail;
	}
	GradStat prefix;
	idx_t prefix_count = 0;
	idx_t begin = 0, end = 0;
	for (idx_t cut = 1; cut < ordered.size(); cut++) {
		prefix.Add(ordered[cut - 1].stat);
		prefix_count += ordered[cut - 1].count;
		// Retain the original orientation and tie break by observation count.
		const bool use_prefix = prefix_count <= present_count - prefix_count;
		const auto &matching = use_prefix ? prefix : suffix[cut];
		const auto matching_count = use_prefix ? prefix_count : present_count - prefix_count;
		// Keep the default gain calculation's rounding and tie breaks. A positive
		// minimum requires direct sums for both children, as in the numeric scan.
		const auto rest = options.min_child_weight > 0 ? (use_prefix ? suffix[cut] : prefix)
		                                               : parent.Without(matching).Without(missing_stat);
		const auto rest_count = present_count - matching_count;
		const auto previous_gain = best.gain;
		GradStat left_m = rest;
		left_m.Add(missing_stat);
		ConsiderSplit(best, feature, 0, SplitCompare::IN, true, left_m, matching, parent, rest_count + missing_count,
		              matching_count, options);
		GradStat right_m = matching;
		right_m.Add(missing_stat);
		ConsiderSplit(best, feature, 0, SplitCompare::IN, false, rest, right_m, parent, rest_count,
		              matching_count + missing_count, options);
		if (best.gain > previous_gain) {
			begin = use_prefix ? 0 : cut;
			end = use_prefix ? cut : ordered.size();
		}
	}
	const auto partition_gain = best.gain;
	if (include_missing_split) {
		ConsiderMissingSplit(best, feature, suffix.front(), missing_stat, missing_count, present_count, parent,
		                     options);
	}
	if (best.gain > partition_gain || begin == end) {
		return;
	}
	if (end - begin == 1) {
		best.compare = SplitCompare::EQUAL;
		best.threshold = ordered[begin].category;
	} else {
		best.categories.reserve(end - begin);
		for (idx_t i = begin; i < end; i++) {
			best.categories.push_back(ordered[i].category);
		}
		std::sort(best.categories.begin(), best.categories.end());
	}
}

void FindBestHistogramSplit(SplitCandidate &best, idx_t feature, const vector<HistogramEntry> &hist,
                            const vector<double> &thresholds, idx_t row_count, const GradStat &parent,
                            const TrainOptions &options) {
	if (hist.empty()) {
		return;
	}
	const auto &missing_stat = hist.back().stat;
	const auto missing_count = hist.back().count;
	const auto present_count = row_count - missing_count;
	const auto suffix = options.min_child_weight > 0 ? PresentSuffix(hist) : vector<GradStat> {};
	GradStat left_present;
	idx_t left_count = 0;
	for (idx_t b = 0; b < thresholds.size(); b++) {
		left_present.Add(hist[b].stat);
		left_count += hist[b].count;
		auto right_count = present_count - left_count;
		if (left_count == 0 || right_count == 0) {
			continue;
		}
		auto right_present = suffix.empty() ? parent.Without(left_present).Without(missing_stat) : suffix[b + 1];
		auto threshold = thresholds[b];
		GradStat left_m = left_present;
		left_m.Add(missing_stat);
		ConsiderSplit(best, feature, threshold, SplitCompare::LESS, true, left_m, right_present, parent,
		              left_count + missing_count, right_count, options);
		GradStat right_m = right_present;
		right_m.Add(missing_stat);
		ConsiderSplit(best, feature, threshold, SplitCompare::LESS, false, left_present, right_m, parent, left_count,
		              right_count + missing_count, options);
	}
	ConsiderMissingSplit(best, feature, suffix.empty() ? parent.Without(missing_stat) : suffix.front(), missing_stat,
	                     missing_count, present_count, parent, options);
}

SplitCandidate FindBestSplit(const vector<vector<double>> &x, const TreeHistograms &tree_hists,
                             const Histograms &histograms, const vector<idx_t> &rows, const GradStat &parent) {
	vector<SplitCandidate> candidates(tree_hists.features.size());
	tree_hists.ScanFeatures(rows.size(), [&](idx_t i) {
		const auto f = tree_hists.features[i];
		auto &best = candidates[i];
		const auto &binning = tree_hists.binnings[f];
		if (binning.categorical) {
			FindBestCategoricalSplit(best, f, x, tree_hists.gradients, tree_hists.hessians, rows, parent,
			                         tree_hists.options);
		} else {
			FindBestHistogramSplit(best, f, histograms[f], binning.thresholds, rows.size(), parent, tree_hists.options);
		}
	});
	// Preserve the original feature order (and its exact-gain tie break) under every thread budget.
	SplitCandidate best;
	for (auto &candidate : candidates) {
		if (candidate.gain > best.gain) {
			best = std::move(candidate);
		}
	}
	return best;
}

idx_t BuildLeaf(BoostTree &tree, double value) {
	TreeNode node;
	node.is_leaf = true;
	node.value = value;
	tree.nodes.push_back(node);
	return tree.nodes.size() - 1;
}

TreeNode MakeSplitNode(const SplitCandidate &split, const GradStat &parent) {
	TreeNode node;
	node.is_leaf = false;
	node.feature = split.feature;
	node.threshold = split.threshold;
	node.compare = split.compare;
	node.categories = split.categories;
	node.default_left = split.default_left;
	node.gain = split.gain;
	node.cover = parent.h;
	return node;
}

void PartitionRows(const vector<vector<double>> &x, const vector<idx_t> &rows, const SplitCandidate &split,
                   vector<idx_t> &left_rows, vector<idx_t> &right_rows) {
	left_rows.clear();
	right_rows.clear();
	left_rows.reserve(rows.size());
	right_rows.reserve(rows.size());
	TreeNode node;
	node.threshold = split.threshold;
	node.compare = split.compare;
	node.categories = split.categories;
	node.default_left = split.default_left;
	for (auto row : rows) {
		auto value = x[row][split.feature];
		if (NodeGoesLeft(node, value)) {
			left_rows.push_back(row);
		} else {
			right_rows.push_back(row);
		}
	}
}

idx_t GrowDepthwise(BoostTree &tree, const vector<vector<double>> &x, const TreeHistograms &builder,
                    Histograms histograms, const vector<idx_t> &rows, const GradStat &parent, idx_t depth) {
	const auto &options = builder.options;
	if (depth >= options.max_depth || rows.size() < 2 * options.min_samples_leaf) {
		return BuildLeaf(tree, LeafWeight(parent, options));
	}
	auto split = FindBestSplit(x, builder, histograms, rows, parent);
	if (!std::isfinite(split.gain) || split.gain <= 0) {
		return BuildLeaf(tree, LeafWeight(parent, options));
	}
	vector<idx_t> left_rows;
	vector<idx_t> right_rows;
	PartitionRows(x, rows, split, left_rows, right_rows);
	// Check the actual partitions too. Histogram sums can group terms differently.
	auto left_stat = SumStats(builder.gradients, builder.hessians, left_rows);
	auto right_stat = SumStats(builder.gradients, builder.hessians, right_rows);
	if (!ChildFeasible(left_stat, left_rows.size(), options) ||
	    !ChildFeasible(right_stat, right_rows.size(), options)) {
		return BuildLeaf(tree, LeafWeight(parent, options));
	}

	auto node = MakeSplitNode(split, parent);
	auto node_idx = tree.nodes.size();
	tree.nodes.push_back(node);
	Histograms left_hist, right_hist;
	if (depth + 1 < options.max_depth &&
	    MaxValue(left_rows.size(), right_rows.size()) >= 2 * options.min_samples_leaf) {
		builder.Children(std::move(histograms), left_rows, right_rows, left_hist, right_hist);
	}
	tree.nodes[node_idx].left = GrowDepthwise(tree, x, builder, std::move(left_hist), left_rows, left_stat, depth + 1);
	tree.nodes[node_idx].right =
	    GrowDepthwise(tree, x, builder, std::move(right_hist), right_rows, right_stat, depth + 1);
	return node_idx;
}

struct LossguideCandidate {
	idx_t node_idx;
	idx_t depth;
	SplitCandidate split;
	vector<idx_t> rows;
	Histograms histograms;
};

struct LossguideCandidateCompare {
	bool operator()(const LossguideCandidate &a, const LossguideCandidate &b) const {
		if (a.split.gain != b.split.gain) {
			return a.split.gain < b.split.gain;
		}
		return a.node_idx > b.node_idx;
	}
};

using LossguideQueue = vector<LossguideCandidate>;

void EnqueueLossguideCandidate(LossguideQueue &candidates, const vector<vector<double>> &x,
                               const TreeHistograms &builder, Histograms histograms, vector<idx_t> rows,
                               const GradStat &parent, idx_t node_idx, idx_t depth) {
	const auto &options = builder.options;
	if ((options.max_depth > 0 && depth >= options.max_depth) || rows.size() < 2 * options.min_samples_leaf) {
		return;
	}
	auto split = FindBestSplit(x, builder, histograms, rows, parent);
	if (!std::isfinite(split.gain) || split.gain <= 0) {
		return;
	}
	candidates.push_back({node_idx, depth, std::move(split), std::move(rows), std::move(histograms)});
	std::push_heap(candidates.begin(), candidates.end(), LossguideCandidateCompare {});
}

void GrowLossguide(BoostTree &tree, const vector<vector<double>> &x, const TreeHistograms &builder,
                   const vector<idx_t> &rows) {
	const auto &options = builder.options;
	const auto &gradients = builder.gradients;
	const auto &hessians = builder.hessians;
	auto root_stat = SumStats(gradients, hessians, rows);
	BuildLeaf(tree, LeafWeight(root_stat, options));

	LossguideQueue candidates;
	EnqueueLossguideCandidate(candidates, x, builder, builder.Build(rows), rows, root_stat, 0, 0);
	idx_t leaf_count = 1;
	while (leaf_count < options.max_leaves && !candidates.empty()) {
		std::pop_heap(candidates.begin(), candidates.end(), LossguideCandidateCompare {});
		auto candidate = std::move(candidates.back());
		candidates.pop_back();

		vector<idx_t> left_rows;
		vector<idx_t> right_rows;
		PartitionRows(x, candidate.rows, candidate.split, left_rows, right_rows);

		auto parent = SumStats(gradients, hessians, candidate.rows);
		auto left_stat = SumStats(gradients, hessians, left_rows);
		auto right_stat = SumStats(gradients, hessians, right_rows);
		if (!ChildFeasible(left_stat, left_rows.size(), options) ||
		    !ChildFeasible(right_stat, right_rows.size(), options)) {
			continue;
		}
		auto left_idx = BuildLeaf(tree, LeafWeight(left_stat, options));
		auto right_idx = BuildLeaf(tree, LeafWeight(right_stat, options));

		auto node = MakeSplitNode(candidate.split, parent);
		node.left = left_idx;
		node.right = right_idx;
		tree.nodes[candidate.node_idx] = node;
		leaf_count++;

		const auto depth = candidate.depth + 1;
		if (leaf_count == options.max_leaves || (options.max_depth && depth >= options.max_depth)) {
			continue;
		}
		Histograms left_hist, right_hist;
		builder.Children(std::move(candidate.histograms), left_rows, right_rows, left_hist, right_hist);
		EnqueueLossguideCandidate(candidates, x, builder, std::move(left_hist), std::move(left_rows), left_stat,
		                          left_idx, depth);
		EnqueueLossguideCandidate(candidates, x, builder, std::move(right_hist), std::move(right_rows), right_stat,
		                          right_idx, depth);
	}
}

//! A shared split may leave an entire parent on one side (no contribution).
//! A split creating an undersized nonempty child disqualifies the whole candidate.
double ObliviousLeafGain(const GradStat &parent, const GradStat &left, const GradStat &right, idx_t left_count,
                         idx_t right_count, const TrainOptions &options) {
	if (!left_count || !right_count) {
		return 0;
	}
	if (!ChildFeasible(left, left_count, options) || !ChildFeasible(right, right_count, options)) {
		return -std::numeric_limits<double>::infinity();
	}
	auto gain = SplitGain(left, right, parent, options);
	return std::isfinite(gain) && gain > 0 ? gain : 0;
}

double ObliviousHistogramLeafGain(const GradStat &parent, const HistogramEntry &missing, const GradStat &left_present,
                                  GradStat right, idx_t left_count, idx_t right_count, bool default_left,
                                  const TrainOptions &options) {
	auto left = left_present;
	if (default_left) {
		left.Add(missing.stat);
		left_count += missing.count;
	} else {
		right.Add(missing.stat);
		right_count += missing.count;
	}
	return ObliviousLeafGain(parent, left, right, left_count, right_count, options);
}

//! CatBoost-style symmetric trees: one shared (feature, threshold) per depth level.
//! Continuous candidates are scored from precomputed global bins (same path as depthwise/lossguide).
void GrowOblivious(BoostTree &tree, const vector<vector<double>> &x, const TreeHistograms &builder,
                   const vector<idx_t> &rows) {
	const auto &gradients = builder.gradients;
	const auto &hessians = builder.hessians;
	const auto &binnings = builder.binnings;
	const auto &feature_subset = builder.features;
	const auto &options = builder.options;
	vector<Histograms> level_hist;
	level_hist.push_back(builder.Build(rows));
	auto root_stat = SumStats(gradients, hessians, rows);
	BuildLeaf(tree, LeafWeight(root_stat, options));

	vector<vector<idx_t>> level_rows;
	level_rows.push_back(rows);
	vector<idx_t> level_nodes = {0};
	vector<GradStat> level_stats = {root_stat};

	for (idx_t depth = 0; depth < options.max_depth; depth++) {
		SplitCandidate best;
		double best_total = -std::numeric_limits<double>::infinity();

		// Shared continuous candidates: one histogram pass per (leaf, feature), then prefix-sum gains.
		for (auto f : feature_subset) {
			if (binnings[f].categorical) {
				continue;
			}
			auto &thresholds = binnings[f].thresholds;
			if (!binnings[f].NeedsHistogram()) {
				continue;
			}
			vector<HistogramEntry> prefix(level_rows.size());
			vector<vector<GradStat>> suffix;
			if (options.min_child_weight > 0) {
				for (const auto &hist : level_hist) {
					suffix.push_back(PresentSuffix(hist[f]));
				}
			}
			for (idx_t b = 0; b < thresholds.size(); b++) {
				for (idx_t i = 0; i < level_rows.size(); i++) {
					const auto &bin = level_hist[i][f][b];
					prefix[i].stat.Add(bin.stat);
					prefix[i].count += bin.count;
				}
				for (bool default_left : {true, false}) {
					double total = 0;
					for (idx_t i = 0; i < level_rows.size(); i++) {
						const auto &missing = level_hist[i][f].back();
						const auto right_count = level_rows[i].size() - missing.count - prefix[i].count;
						const auto right = suffix.empty() ? level_stats[i].Without(prefix[i].stat).Without(missing.stat)
						                                  : suffix[i][b + 1];
						total += ObliviousHistogramLeafGain(level_stats[i], missing, prefix[i].stat, right,
						                                    prefix[i].count, right_count, default_left, options);
					}
					if (total > 0 && total > best_total) {
						best_total = total;
						best.feature = f;
						best.threshold = thresholds[b];
						best.compare = SplitCompare::LESS;
						best.default_left = default_left;
						best.categories.clear();
						best.gain = total;
					}
				}
			}
			if (binnings[f].has_missing) {
				double total = 0;
				for (idx_t i = 0; i < level_rows.size(); i++) {
					const auto &missing = level_hist[i][f].back();
					const auto present = suffix.empty() ? level_stats[i].Without(missing.stat) : suffix[i].front();
					total += ObliviousLeafGain(level_stats[i], present, missing.stat,
					                           level_rows[i].size() - missing.count, missing.count, options);
				}
				if (total > 0 && total > best_total) {
					best_total = total;
					best = SplitCandidate {};
					best.feature = f;
					best.compare = SplitCompare::IN;
					best.default_left = false;
					best.gain = total;
				}
			}
		}

		// Shared categorical partitions: pool target statistics across the current level, then score.
		for (auto f : feature_subset) {
			if (!binnings[f].categorical) {
				continue;
			}
			vector<idx_t> pooled;
			for (auto &leaf_rows : level_rows) {
				pooled.insert(pooled.end(), leaf_rows.begin(), leaf_rows.end());
			}
			if (pooled.size() < 2 * options.min_samples_leaf) {
				continue;
			}
			auto parent = SumStats(gradients, hessians, pooled);
			vector<idx_t> left, right;
			auto consider = [&](const SplitCandidate &candidate) {
				double total = 0;
				for (idx_t i = 0; i < level_rows.size(); i++) {
					PartitionRows(x, level_rows[i], candidate, left, right);
					total +=
					    ObliviousLeafGain(level_stats[i], SumStats(gradients, hessians, left),
					                      SumStats(gradients, hessians, right), left.size(), right.size(), options);
				}
				if (total > 0 && total > best_total) {
					best_total = total;
					best = candidate;
					best.gain = total;
				}
			};
			SplitCandidate local;
			FindBestCategoricalSplit(local, f, x, gradients, hessians, pooled, parent, options, false);
			if (std::isfinite(local.gain) && local.gain > 0) {
				consider(local);
			}
			// The pooled category winner can be illegal in one parent. Score
			// missingness independently on the actual leaves at this level.
			if (std::any_of(pooled.begin(), pooled.end(), [&](idx_t row) { return IsMissing(x[row][f]); })) {
				SplitCandidate missing;
				missing.feature = f;
				missing.compare = SplitCompare::IN;
				missing.default_left = false;
				consider(missing);
			}
		}

		if (!std::isfinite(best_total) || best_total <= 0) {
			break;
		}

		// Validate the entire level against the actual row sums before replacing
		// any parent. Otherwise a rounding difference could leave a partial tree.
		vector<vector<idx_t>> next_rows(level_rows.size() * 2);
		vector<idx_t> next_nodes;
		vector<Histograms> next_hist;
		vector<GradStat> next_stats;
		next_stats.reserve(next_rows.size());
		for (idx_t i = 0; i < level_rows.size(); i++) {
			PartitionRows(x, level_rows[i], best, next_rows[2 * i], next_rows[2 * i + 1]);
		}
		for (const auto &child_rows : next_rows) {
			auto child = SumStats(gradients, hessians, child_rows);
			if (!child_rows.empty() && !ChildFeasible(child, child_rows.size(), options)) {
				return;
			}
			next_stats.push_back(child);
		}
		next_nodes.reserve(level_nodes.size() * 2);
		for (idx_t i = 0; i < level_nodes.size(); i++) {
			const auto &left_rows = next_rows[2 * i];
			const auto &right_rows = next_rows[2 * i + 1];
			auto parent = level_stats[i];
			const auto &left_stat = next_stats[2 * i];
			const auto &right_stat = next_stats[2 * i + 1];
			if (depth + 1 < options.max_depth) {
				Histograms left_hist, right_hist;
				builder.Children(std::move(level_hist[i]), left_rows, right_rows, left_hist, right_hist);
				next_hist.push_back(std::move(left_hist));
				next_hist.push_back(std::move(right_hist));
			}
			auto left_idx = BuildLeaf(tree, LeafWeight(left_rows.empty() ? parent : left_stat, options));
			auto right_idx = BuildLeaf(tree, LeafWeight(right_rows.empty() ? parent : right_stat, options));
			auto node = MakeSplitNode(best, parent);
			node.gain = ObliviousLeafGain(parent, left_stat, right_stat, left_rows.size(), right_rows.size(), options);
			node.left = left_idx;
			node.right = right_idx;
			tree.nodes[level_nodes[i]] = node;
			next_nodes.push_back(left_idx);
			next_nodes.push_back(right_idx);
		}
		level_hist = std::move(next_hist);
		level_stats = std::move(next_stats);
		level_rows = std::move(next_rows);
		level_nodes = std::move(next_nodes);
	}
}

void GrowTree(BoostTree &tree, const vector<vector<double>> &x, const vector<BinColumn> &bins,
              const vector<FeatureBinning> &binnings, const vector<double> &gradients, const vector<double> &hessians,
              const vector<idx_t> &rows, const vector<idx_t> &feature_subset, const TrainOptions &options) {
	TreeHistograms builder {bins, binnings, gradients, hessians, feature_subset, options};
	if (options.growth_policy == GrowthPolicy::LOSSGUIDE) {
		GrowLossguide(tree, x, builder, rows);
	} else if (options.growth_policy == GrowthPolicy::OBLIVIOUS) {
		GrowOblivious(tree, x, builder, rows);
	} else {
		GrowDepthwise(tree, x, builder, builder.Build(rows), rows, SumStats(gradients, hessians, rows), 0);
	}
}

vector<idx_t> SampleRows(const vector<idx_t> &pool, double subsample, SimpleRng &rng) {
	if (subsample >= 1.0 || pool.empty()) {
		return pool;
	}
	auto all = pool;
	idx_t keep = MaxValue<idx_t>(1, static_cast<idx_t>(std::ceil(subsample * static_cast<double>(all.size()))));
	keep = MinValue<idx_t>(keep, all.size());
	for (idx_t i = 0; i < keep; i++) {
		idx_t j = i + rng.Bounded(all.size() - i);
		std::swap(all[i], all[j]);
	}
	all.resize(keep);
	std::sort(all.begin(), all.end());
	return all;
}

vector<idx_t> SampleFeatures(idx_t n_features, double colsample, SimpleRng &rng) {
	vector<idx_t> all(n_features);
	std::iota(all.begin(), all.end(), 0);
	if (colsample >= 1.0 || n_features == 0) {
		return all;
	}
	idx_t keep = MaxValue<idx_t>(1, static_cast<idx_t>(std::ceil(colsample * static_cast<double>(n_features))));
	keep = MinValue<idx_t>(keep, n_features);
	for (idx_t i = 0; i < keep; i++) {
		idx_t j = i + rng.Bounded(n_features - i);
		std::swap(all[i], all[j]);
	}
	all.resize(keep);
	std::sort(all.begin(), all.end());
	return all;
}

double ApplyTree(const BoostTree &tree, const vector<double> &features) {
	idx_t node_idx = 0;
	while (true) {
		auto &node = tree.nodes[node_idx];
		if (node.is_leaf) {
			return node.value;
		}
		node_idx = NodeGoesLeft(node, features[node.feature]) ? node.left : node.right;
	}
}

vector<double> NormalizeWeights(const vector<double> &y, const vector<double> &weights_in) {
	vector<double> weights(y.size(), 1.0);
	if (!weights_in.empty()) {
		if (weights_in.size() != y.size()) {
			throw InvalidInputException("duckboost: sample weight count (%llu) must match row count (%llu)",
			                            (unsigned long long)weights_in.size(), (unsigned long long)y.size());
		}
		for (idx_t i = 0; i < y.size(); i++) {
			if (!std::isfinite(weights_in[i]) || weights_in[i] < 0) {
				throw InvalidInputException("duckboost: sample weights must be finite and >= 0");
			}
			weights[i] = weights_in[i];
		}
	}
	return weights;
}

void ApplyClassWeights(vector<double> &weights, const vector<double> &y, const TrainOptions &options, idx_t n_classes,
                       const vector<idx_t> &train_rows) {
	if (options.class_weight.empty()) {
		return;
	}
	for (auto label : y) {
		if (!(label >= 0 && label < static_cast<double>(n_classes) && label == std::floor(label))) {
			throw InvalidInputException("duckboost: class_weight requires valid integer class labels");
		}
	}
	vector<double> multipliers(n_classes, 1.0);
	auto lower = StringUtil::Lower(options.class_weight);
	if (lower == "balanced") {
		vector<double> counts(n_classes, 0);
		double total = 0;
		for (auto i : train_rows) {
			auto label = static_cast<idx_t>(y[i]);
			counts[label] += weights[i];
			total += weights[i];
		}
		for (idx_t c = 0; c < n_classes; c++) {
			if (counts[c] <= 0) {
				multipliers[c] = 0;
			} else {
				multipliers[c] = total / (static_cast<double>(n_classes) * counts[c]);
			}
		}
	} else {
		auto parts = StringUtil::Split(options.class_weight, ',');
		if (parts.size() != n_classes) {
			throw InvalidInputException("duckboost: class_weight list length (%llu) must match n_classes (%llu)",
			                            (unsigned long long)parts.size(), (unsigned long long)n_classes);
		}
		for (idx_t c = 0; c < n_classes; c++) {
			StringUtil::Trim(parts[c]);
			multipliers[c] = ParseTrainingReal("class_weight", parts[c]);
			if (!(multipliers[c] >= 0) || !std::isfinite(multipliers[c])) {
				throw InvalidInputException("duckboost: class_weight values must be finite and >= 0");
			}
		}
	}
	for (idx_t i = 0; i < y.size(); i++) {
		auto label = static_cast<idx_t>(y[i]);
		weights[i] *= multipliers[label];
	}
}

double WeightedMean(const vector<double> &y, const vector<double> &weights, const vector<idx_t> &rows) {
	double sum = 0;
	double wsum = 0;
	for (auto row : rows) {
		sum += weights[row] * y[row];
		wsum += weights[row];
	}
	return wsum > 0 ? sum / wsum : 0;
}

double WeightedQuantile(const vector<double> &values, const vector<double> &weights, const vector<idx_t> &rows,
                        double alpha) {
	vector<std::pair<double, double>> ordered;
	ordered.reserve(rows.size());
	double total_weight = 0;
	for (auto row : rows) {
		if (weights[row] <= 0) {
			continue;
		}
		ordered.emplace_back(values[row], weights[row]);
		total_weight += weights[row];
	}
	if (ordered.empty() || total_weight <= 0) {
		return 0;
	}
	std::sort(ordered.begin(), ordered.end(),
	          [](const std::pair<double, double> &a, const std::pair<double, double> &b) { return a.first < b.first; });
	double cumulative = 0;
	const double target = alpha * total_weight;
	for (auto &entry : ordered) {
		cumulative += entry.second;
		if (cumulative >= target) {
			return entry.first;
		}
	}
	return ordered.back().first;
}

double WeightedExpectile(const vector<double> &values, const vector<double> &weights, const vector<idx_t> &rows,
                         double tau) {
	if (tau == 0.5) {
		return WeightedMean(values, weights, rows);
	}
	bool found = false;
	double lower = 0;
	double upper = 0;
	double total_weight = 0;
	for (auto row : rows) {
		if (weights[row] <= 0) {
			continue;
		}
		if (!found) {
			lower = values[row];
			upper = values[row];
			found = true;
		} else {
			lower = MinValue(lower, values[row]);
			upper = MaxValue(upper, values[row]);
		}
		total_weight += weights[row];
	}
	if (!found || total_weight <= 0) {
		return 0;
	}
	for (idx_t iteration = 0; iteration < 100; iteration++) {
		auto candidate = 0.5 * (lower + upper);
		double gradient = 0;
		for (auto row : rows) {
			auto asymmetry = values[row] >= candidate ? tau : 1.0 - tau;
			gradient += weights[row] * asymmetry * (candidate - values[row]);
		}
		if (gradient > 0) {
			upper = candidate;
		} else {
			lower = candidate;
		}
	}
	return 0.5 * (lower + upper);
}

void RenewQuantileLeaves(BoostTree &tree, const vector<vector<double>> &x, const vector<double> &y,
                         const vector<double> &prediction, const vector<double> &weights, const vector<idx_t> &rows,
                         double alpha) {
	vector<vector<idx_t>> leaf_rows(tree.nodes.size());
	vector<double> residuals(y.size());
	for (auto row : rows) {
		idx_t node_idx = 0;
		while (!tree.nodes[node_idx].is_leaf) {
			auto &node = tree.nodes[node_idx];
			node_idx = NodeGoesLeft(node, x[row][node.feature]) ? node.left : node.right;
		}
		leaf_rows[node_idx].push_back(row);
		residuals[row] = y[row] - prediction[row];
	}
	for (idx_t node_idx = 0; node_idx < tree.nodes.size(); node_idx++) {
		if (tree.nodes[node_idx].is_leaf) {
			tree.nodes[node_idx].value = WeightedQuantile(residuals, weights, leaf_rows[node_idx], alpha);
		}
	}
}

double RegressionLossValue(RegressionLoss loss, double alpha, double y, double prediction) {
	auto error = prediction - y;
	switch (loss) {
	case RegressionLoss::ABSOLUTE_ERROR:
		return std::fabs(error);
	case RegressionLoss::QUANTILE:
		return error >= 0 ? (1.0 - alpha) * error : -alpha * error;
	case RegressionLoss::EXPECTILE: {
		auto asymmetry = y >= prediction ? alpha : 1.0 - alpha;
		return asymmetry * error * error;
	}
	case RegressionLoss::SQUARED_ERROR:
	default:
		return error * error;
	}
}

double EvalValidRegression(const vector<double> &y, const vector<double> &prediction, const vector<idx_t> &rows,
                           const vector<double> &weights, RegressionLoss loss, double alpha) {
	double total_loss = 0;
	double wsum = 0;
	for (auto row : rows) {
		total_loss += weights[row] * RegressionLossValue(loss, alpha, y[row], prediction[row]);
		wsum += weights[row];
	}
	return wsum > 0 ? total_loss / wsum : std::numeric_limits<double>::infinity();
}

double EvalValidBinaryLogloss(const vector<double> &y, const vector<double> &prediction, const vector<idx_t> &rows,
                              const vector<double> &weights) {
	double loss = 0;
	double wsum = 0;
	for (auto row : rows) {
		double p = 1.0 / (1.0 + std::exp(-prediction[row]));
		p = std::min(1.0 - 1e-15, std::max(1e-15, p));
		loss += weights[row] * -(y[row] * std::log(p) + (1.0 - y[row]) * std::log(1.0 - p));
		wsum += weights[row];
	}
	return wsum > 0 ? loss / wsum : std::numeric_limits<double>::infinity();
}

double EvalValidMulticlassLogloss(const vector<double> &y, const vector<vector<double>> &prediction, idx_t n_classes,
                                  const vector<idx_t> &rows, const vector<double> &weights) {
	double loss = 0;
	double wsum = 0;
	for (auto row : rows) {
		double max_score = prediction[row][0];
		for (idx_t c = 1; c < n_classes; c++) {
			max_score = MaxValue(max_score, prediction[row][c]);
		}
		double sum_exp = 0;
		for (idx_t c = 0; c < n_classes; c++) {
			sum_exp += std::exp(prediction[row][c] - max_score);
		}
		auto label = static_cast<idx_t>(y[row]);
		double p = std::exp(prediction[row][label] - max_score) / sum_exp;
		p = std::min(1.0 - 1e-15, std::max(1e-15, p));
		loss += weights[row] * -std::log(p);
		wsum += weights[row];
	}
	return wsum > 0 ? loss / wsum : std::numeric_limits<double>::infinity();
}

vector<bool> ResolveCategoricalFeatures(const vector<string> &tokens, const vector<string> &feature_names) {
	vector<bool> categorical(feature_names.size(), false);
	for (auto &token : tokens) {
		bool is_index = !token.empty();
		for (auto ch : token) {
			if (ch < '0' || ch > '9') {
				is_index = false;
				break;
			}
		}
		if (is_index) {
			idx_t feature_idx = 0;
			for (auto ch : token) {
				auto digit = static_cast<idx_t>(ch - '0');
				if (feature_idx > (std::numeric_limits<idx_t>::max() - digit) / 10) {
					throw InvalidInputException("duckboost: categorical feature index '%s' is out of range", token);
				}
				feature_idx = feature_idx * 10 + digit;
			}
			if (feature_idx >= feature_names.size()) {
				throw InvalidInputException("duckboost: categorical feature index '%s' is out of range", token);
			}
			categorical[feature_idx] = true;
			continue;
		}

		auto match = std::find(feature_names.begin(), feature_names.end(), token);
		if (match == feature_names.end()) {
			throw InvalidInputException("duckboost: unknown categorical feature '%s'", token);
		}
		categorical[static_cast<idx_t>(match - feature_names.begin())] = true;
	}
	return categorical;
}

BoostModel TrainReference(const vector<double> &y, const vector<vector<double>> &x, const TrainOptions &options,
                          const vector<double> &weights_in, const TrainingRows &split) {
	if (y.size() != x.size()) {
		throw InvalidInputException("duckboost: y/x row count mismatch");
	}
	if (y.empty()) {
		throw InvalidInputException("duckboost: cannot train on empty dataset");
	}
	idx_t n_features = x[0].size();
	for (auto &row : x) {
		if (row.size() != n_features) {
			throw InvalidInputException("duckboost: jagged feature rows are not supported");
		}
	}

	BoostModel model;
	model.backend = BoostBackend::REFERENCE;
	model.task = options.task;
	model.loss = options.loss;
	model.objective_alpha = options.objective_alpha;
	model.learning_rate = options.learning_rate;
	model.n_features = n_features;
	model.n_raw_features = n_features;
	model.feature_names = options.feature_names;
	if (model.feature_names.empty()) {
		for (idx_t i = 0; i < n_features; i++) {
			model.feature_names.push_back("f" + std::to_string(i));
		}
	} else if (model.feature_names.size() != n_features) {
		throw InvalidInputException("duckboost: feature_names count (%llu) must match feature width (%llu)",
		                            (unsigned long long)model.feature_names.size(), (unsigned long long)n_features);
	}
	auto categorical_features = ResolveCategoricalFeatures(options.categorical_features, model.feature_names);

	auto weights = NormalizeWeights(y, weights_in);
	SimpleRng rng(options.seed);

	const auto &train_rows = split.train_rows;
	const auto &valid_rows = split.valid_rows;

	// Global quantile histogram boundaries (and per-row bin ids) are fixed before boosting.
	auto binnings = BuildFeatureBinnings(x, train_rows, categorical_features, options.max_bins);
	auto bins = AssignFeatureBins(x, binnings);

	double best_valid = std::numeric_limits<double>::infinity();
	idx_t best_rounds = 0;
	idx_t rounds_since_improve = 0;

	if (options.task == BoostTask::MULTICLASS) {
		const idx_t n_classes = ResolveClassCount(y, options, split.train_rows);
		for (auto label : y) {
			if (static_cast<idx_t>(label) >= n_classes) {
				throw InvalidInputException("duckboost: multiclass label %g >= n_classes %llu", label,
				                            (unsigned long long)n_classes);
			}
		}
		model.n_classes = n_classes;
		ApplyClassWeights(weights, y, options, n_classes, train_rows);

		vector<double> class_weight_sum(n_classes, 0);
		double total_w = 0;
		for (auto row : train_rows) {
			auto label = static_cast<idx_t>(y[row]);
			class_weight_sum[label] += weights[row];
			total_w += weights[row];
		}
		model.base_scores.assign(n_classes, 0);
		for (idx_t c = 0; c < n_classes; c++) {
			auto prior = class_weight_sum[c] / MaxValue(total_w, 1e-12);
			prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
			model.base_scores[c] = std::log(prior);
		}
		model.base_score = model.base_scores[0];

		vector<vector<double>> prediction(y.size(), model.base_scores);
		for (idx_t round = 0; round < options.n_estimators; round++) {
			auto grow_rows = SampleRows(train_rows, options.subsample, rng);
			auto feature_subset = SampleFeatures(n_features, options.colsample_bytree, rng);
			for (idx_t c = 0; c < n_classes; c++) {
				vector<double> gradients(y.size());
				vector<double> hessians(y.size());
				for (idx_t i = 0; i < y.size(); i++) {
					double max_score = prediction[i][0];
					for (idx_t k = 1; k < n_classes; k++) {
						max_score = MaxValue(max_score, prediction[i][k]);
					}
					double sum_exp = 0;
					for (idx_t k = 0; k < n_classes; k++) {
						sum_exp += std::exp(prediction[i][k] - max_score);
					}
					double p = std::exp(prediction[i][c] - max_score) / sum_exp;
					double target = (static_cast<idx_t>(y[i]) == c) ? 1.0 : 0.0;
					gradients[i] = weights[i] * (p - target);
					hessians[i] = weights[i] * std::max(p * (1.0 - p), 1e-6);
				}
				BoostTree tree;
				GrowTree(tree, x, bins, binnings, gradients, hessians, grow_rows, feature_subset, options);
				for (idx_t i = 0; i < y.size(); i++) {
					prediction[i][c] += options.learning_rate * ApplyTree(tree, x[i]);
				}
				model.trees.push_back(std::move(tree));
			}
			if (!valid_rows.empty() && options.early_stopping_rounds > 0) {
				auto metric = EvalValidMulticlassLogloss(y, prediction, n_classes, valid_rows, weights);
				if (metric < best_valid - 1e-12) {
					best_valid = metric;
					best_rounds = round + 1;
					rounds_since_improve = 0;
				} else {
					rounds_since_improve++;
					if (rounds_since_improve >= options.early_stopping_rounds) {
						break;
					}
				}
			}
		}
		if (!valid_rows.empty() && options.early_stopping_rounds > 0 && best_rounds > 0 &&
		    best_rounds * n_classes < model.trees.size()) {
			model.trees.resize(best_rounds * n_classes);
		}
		return model;
	}

	if (options.task == BoostTask::BINARY) {
		for (auto label : y) {
			if (!(label == 0.0 || label == 1.0)) {
				throw InvalidInputException("duckboost: binary task requires labels in {0, 1}");
			}
		}
		ApplyClassWeights(weights, y, options, 2, train_rows);
		double pos = WeightedMean(y, weights, train_rows);
		pos = std::min(1.0 - 1e-6, std::max(1e-6, pos));
		model.base_score = std::log(pos / (1.0 - pos));
	} else {
		if (!options.class_weight.empty()) {
			throw InvalidInputException("duckboost: class_weight is only supported for binary and multiclass tasks");
		}
		switch (options.loss) {
		case RegressionLoss::ABSOLUTE_ERROR:
			model.base_score = WeightedQuantile(y, weights, train_rows, 0.5);
			break;
		case RegressionLoss::QUANTILE:
			model.base_score = WeightedQuantile(y, weights, train_rows, options.objective_alpha);
			break;
		case RegressionLoss::EXPECTILE:
			model.base_score = WeightedExpectile(y, weights, train_rows, options.objective_alpha);
			break;
		case RegressionLoss::SQUARED_ERROR:
		default:
			model.base_score = WeightedMean(y, weights, train_rows);
			break;
		}
	}
	model.n_classes = 1;

	vector<double> prediction(y.size(), model.base_score);
	for (idx_t round = 0; round < options.n_estimators; round++) {
		vector<double> gradients(y.size());
		vector<double> hessians(y.size(), 1.0);
		for (idx_t i = 0; i < y.size(); i++) {
			if (options.task == BoostTask::BINARY) {
				double p = 1.0 / (1.0 + std::exp(-prediction[i]));
				gradients[i] = weights[i] * (p - y[i]);
				hessians[i] = weights[i] * std::max(p * (1.0 - p), 1e-6);
			} else {
				switch (options.loss) {
				case RegressionLoss::ABSOLUTE_ERROR:
					gradients[i] = weights[i] * ((prediction[i] > y[i]) - (prediction[i] < y[i]));
					hessians[i] = weights[i];
					break;
				case RegressionLoss::QUANTILE:
					gradients[i] =
					    weights[i] * (prediction[i] >= y[i] ? 1.0 - options.objective_alpha : -options.objective_alpha);
					hessians[i] = weights[i];
					break;
				case RegressionLoss::EXPECTILE: {
					auto asymmetry =
					    y[i] >= prediction[i] ? 2.0 * options.objective_alpha : 2.0 * (1.0 - options.objective_alpha);
					gradients[i] = weights[i] * asymmetry * (prediction[i] - y[i]);
					hessians[i] = weights[i] * asymmetry;
					break;
				}
				case RegressionLoss::SQUARED_ERROR:
				default:
					gradients[i] = weights[i] * (prediction[i] - y[i]);
					hessians[i] = weights[i];
					break;
				}
			}
		}
		auto grow_rows = SampleRows(train_rows, options.subsample, rng);
		auto feature_subset = SampleFeatures(n_features, options.colsample_bytree, rng);
		BoostTree tree;
		GrowTree(tree, x, bins, binnings, gradients, hessians, grow_rows, feature_subset, options);
		if (options.task == BoostTask::REGRESSION &&
		    (options.loss == RegressionLoss::ABSOLUTE_ERROR || options.loss == RegressionLoss::QUANTILE)) {
			auto alpha = options.loss == RegressionLoss::ABSOLUTE_ERROR ? 0.5 : options.objective_alpha;
			RenewQuantileLeaves(tree, x, y, prediction, weights, grow_rows, alpha);
		}
		for (idx_t i = 0; i < y.size(); i++) {
			prediction[i] += options.learning_rate * ApplyTree(tree, x[i]);
		}
		model.trees.push_back(std::move(tree));

		if (!valid_rows.empty() && options.early_stopping_rounds > 0) {
			double metric =
			    options.task == BoostTask::BINARY
			        ? EvalValidBinaryLogloss(y, prediction, valid_rows, weights)
			        : EvalValidRegression(y, prediction, valid_rows, weights, options.loss, options.objective_alpha);
			if (metric < best_valid - 1e-12) {
				best_valid = metric;
				best_rounds = model.trees.size();
				rounds_since_improve = 0;
			} else {
				rounds_since_improve++;
				if (rounds_since_improve >= options.early_stopping_rounds) {
					break;
				}
			}
		}
	}

	if (!valid_rows.empty() && options.early_stopping_rounds > 0 && best_rounds > 0 &&
	    best_rounds < model.trees.size()) {
		model.trees.resize(best_rounds);
	}
	return model;
}

} // namespace

idx_t ResolveClassCount(const vector<double> &y, const TrainOptions &options, const vector<idx_t> &train_rows) {
	double max_label = -1;
	for (auto v : y) {
		if (!std::isfinite(v) || v < 0 || v != std::floor(v)) {
			throw InvalidInputException(
			    "duckboost: multiclass labels must be integer class indices 0, 1, ..., n_classes - 1 (got %s)",
			    std::to_string(v));
		}
		// Bound the inferred class count before converting a double to an index.
		if (v >= std::numeric_limits<int32_t>::max()) {
			throw InvalidInputException("duckboost: multiclass label %g exceeds the supported class range", v);
		}
	}
	for (auto row : train_rows) {
		max_label = std::max(max_label, y[row]);
	}
	auto n_classes = static_cast<idx_t>(max_label) + 1;
	if (options.n_classes > 0) {
		if (n_classes > options.n_classes) {
			throw InvalidInputException("duckboost: multiclass label %llu is out of range for n_classes = %llu",
			                            (unsigned long long)(n_classes - 1), (unsigned long long)options.n_classes);
		}
		n_classes = options.n_classes;
	}
	for (auto v : y) {
		if (v >= static_cast<double>(n_classes)) {
			throw InvalidInputException("duckboost: multiclass label %g is out of range for n_classes = %llu", v,
			                            (unsigned long long)n_classes);
		}
	}
	if (n_classes < 2) {
		throw InvalidInputException("duckboost: multiclass train requires at least 2 classes");
	}
	return n_classes;
}

BoostModel TrainModel(const vector<double> &y, const vector<vector<double>> &x, const TrainOptions &options,
                      const vector<double> &weights, const vector<bool> &is_validation) {
	TrainingRows split;
	ResolveTrainValidRows(y.size(), options, is_validation, split.train_rows, split.valid_rows);
	return TrainModel(y, x, options, weights, split);
}

BoostModel TrainModel(const vector<double> &y, const vector<vector<double>> &x, const TrainOptions &options,
                      const vector<double> &weights, const TrainingRows &split) {
	if (options.backend == BoostBackend::REFERENCE) {
		return TrainReference(y, x, options, weights, split);
	}
	if (options.growth_policy == GrowthPolicy::OBLIVIOUS && options.backend != BoostBackend::REFERENCE) {
		throw NotImplementedException("duckboost: growth_policy='oblivious' requires backend='reference'");
	}
	if (options.backend == BoostBackend::XGBOOST || options.backend == BoostBackend::CATBOOST) {
		if (options.growth_policy_set || options.max_leaves_set || options.growth_policy != GrowthPolicy::DEPTHWISE) {
			throw NotImplementedException(
			    "duckboost: growth_policy and max_leaves require backend='lightgbm' or 'reference'");
		}
		if (options.loss != RegressionLoss::SQUARED_ERROR || options.objective_alpha_set) {
			throw NotImplementedException(
			    "duckboost: objective '%s' requires backend='lightgbm' or 'reference' for native training",
			    RegressionLossToString(options.loss));
		}
		if (!options.categorical_features.empty()) {
			throw NotImplementedException("duckboost: categorical_features requires backend='lightgbm' or 'reference'");
		}
	}
	if (options.backend == BoostBackend::LIGHTGBM && options.loss == RegressionLoss::EXPECTILE) {
		throw NotImplementedException("duckboost: expectile is supported by the reference backend only");
	}
	if (NativeTrainerCompiled(options.backend)) {
		if (options.class_weight.empty()) {
			return TrainNative(y, x, options, weights, split);
		}
		if (options.task == BoostTask::REGRESSION) {
			throw InvalidInputException("duckboost: class_weight is only supported for binary and multiclass tasks");
		}
		auto native_weights = NormalizeWeights(y, weights);
		ApplyClassWeights(native_weights, y, options,
		                  options.task == BoostTask::MULTICLASS ? ResolveClassCount(y, options, split.train_rows) : 2,
		                  split.train_rows);
		return TrainNative(y, x, options, native_weights, split);
	}
	throw NotImplementedException(
	    "duckboost: native training for backend '%s' is not linked in this build. "
	    "Use backend='reference' to train in-process, or duckboost_import() with a vendor dump. "
	    "Optional CMake flags: DUCKBOOST_WITH_XGBOOST / DUCKBOOST_WITH_LIGHTGBM / DUCKBOOST_WITH_CATBOOST "
	    "(add DUCKBOOST_NATIVE_STUB_ONLY=ON to compile stubs without vendor libs).",
	    BackendToString(options.backend));
}

namespace {

//! Mann–Whitney / Wilcoxon rank AUC with average ranks for tied scores (sklearn-compatible).
double BinaryRocAuc(const vector<uint8_t> &positive, const vector<double> &scores) {
	D_ASSERT(positive.size() == scores.size());
	idx_t n_pos = 0;
	idx_t n_neg = 0;
	for (auto is_pos : positive) {
		if (is_pos) {
			n_pos++;
		} else {
			n_neg++;
		}
	}
	if (n_pos == 0 || n_neg == 0) {
		throw InvalidInputException(
		    "duckboost: roc_auc requires both positive and negative labels in the evaluation set");
	}
	vector<idx_t> order(scores.size());
	std::iota(order.begin(), order.end(), 0);
	std::sort(order.begin(), order.end(), [&](idx_t a, idx_t b) {
		if (scores[a] != scores[b]) {
			return scores[a] < scores[b];
		}
		return a < b;
	});
	double rank_sum_pos = 0;
	idx_t i = 0;
	const idx_t n = order.size();
	while (i < n) {
		idx_t j = i;
		while (j + 1 < n && scores[order[j + 1]] == scores[order[i]]) {
			j++;
		}
		// 1-based ranks i+1 .. j+1; ties share the average rank.
		const double avg_rank = static_cast<double>(i + j + 2) / 2.0;
		for (idx_t k = i; k <= j; k++) {
			if (positive[order[k]]) {
				rank_sum_pos += avg_rank;
			}
		}
		i = j + 1;
	}
	return (rank_sum_pos - static_cast<double>(n_pos) * static_cast<double>(n_pos + 1) / 2.0) /
	       (static_cast<double>(n_pos) * static_cast<double>(n_neg));
}

void RequireClassification(const BoostModel &model, const string &metric) {
	if (model.task != BoostTask::BINARY && model.task != BoostTask::MULTICLASS) {
		throw InvalidInputException("duckboost: metric '%s' requires a binary or multiclass model", metric);
	}
}

idx_t ClassificationLabel(const BoostModel &model, double y, idx_t n_classes, const string &metric) {
	if (!std::isfinite(y) || y < 0 || y != std::floor(y)) {
		throw InvalidInputException("duckboost: %s expects non-negative integer class labels", metric);
	}
	// Check the upper bound before converting, including for very large finite labels.
	if (model.task == BoostTask::BINARY) {
		if (y > 1) {
			throw InvalidInputException("duckboost: binary %s expects labels 0 or 1", metric);
		}
	} else if (y >= static_cast<double>(n_classes)) {
		throw InvalidInputException("duckboost: multiclass label out of range during %s", metric);
	}
	return static_cast<idx_t>(y);
}

double EvaluateRocAucOvr(const BoostModel &model, const vector<double> &y, const vector<vector<double>> &x) {
	RequireClassification(model, "roc_auc_ovr");
	const idx_t n = y.size();
	vector<vector<double>> proba(n);
	idx_t n_classes = 0;
	for (idx_t i = 0; i < n; i++) {
		proba[i] = model.PredictProba(x[i]);
		n_classes = MaxValue<idx_t>(n_classes, proba[i].size());
	}
	if (model.task == BoostTask::BINARY) {
		n_classes = 2;
	} else if (model.n_classes > 0) {
		n_classes = MaxValue<idx_t>(n_classes, model.n_classes);
	}
	if (n_classes < 2) {
		throw InvalidInputException("duckboost: roc_auc_ovr requires at least 2 classes");
	}
	vector<idx_t> labels(n);
	for (idx_t i = 0; i < n; i++) {
		labels[i] = ClassificationLabel(model, y[i], n_classes, "roc_auc_ovr");
		if (proba[i].size() < n_classes) {
			proba[i].resize(n_classes, 0);
		}
	}
	if (model.task == BoostTask::BINARY) {
		vector<uint8_t> positive(n);
		vector<double> scores(n);
		for (idx_t i = 0; i < n; i++) {
			positive[i] = labels[i] == 1 ? 1 : 0;
			scores[i] = proba[i].size() >= 2 ? proba[i][1] : model.Predict(x[i]);
		}
		return BinaryRocAuc(positive, scores);
	}
	double sum_auc = 0;
	for (idx_t c = 0; c < n_classes; c++) {
		vector<uint8_t> positive(n);
		vector<double> scores(n);
		for (idx_t i = 0; i < n; i++) {
			positive[i] = labels[i] == c ? 1 : 0;
			scores[i] = proba[i][c];
		}
		sum_auc += BinaryRocAuc(positive, scores);
	}
	return sum_auc / static_cast<double>(n_classes);
}

double EvaluateRocAucOvo(const BoostModel &model, const vector<double> &y, const vector<vector<double>> &x) {
	RequireClassification(model, "roc_auc_ovo");
	const idx_t n = y.size();
	vector<vector<double>> proba(n);
	idx_t n_classes = 0;
	for (idx_t i = 0; i < n; i++) {
		proba[i] = model.PredictProba(x[i]);
		n_classes = MaxValue<idx_t>(n_classes, proba[i].size());
	}
	if (model.task == BoostTask::BINARY) {
		n_classes = 2;
	} else if (model.n_classes > 0) {
		n_classes = MaxValue<idx_t>(n_classes, model.n_classes);
	}
	if (n_classes < 2) {
		throw InvalidInputException("duckboost: roc_auc_ovo requires at least 2 classes");
	}
	vector<idx_t> labels(n);
	for (idx_t i = 0; i < n; i++) {
		labels[i] = ClassificationLabel(model, y[i], n_classes, "roc_auc_ovo");
		if (proba[i].size() < n_classes) {
			proba[i].resize(n_classes, 0);
		}
	}
	if (n_classes == 2) {
		vector<uint8_t> positive(n);
		vector<double> scores(n);
		for (idx_t i = 0; i < n; i++) {
			positive[i] = labels[i] == 1 ? 1 : 0;
			scores[i] = proba[i].size() >= 2 ? proba[i][1] : model.Predict(x[i]);
		}
		return BinaryRocAuc(positive, scores);
	}
	double sum_auc = 0;
	idx_t n_pairs = 0;
	for (idx_t a = 0; a < n_classes; a++) {
		for (idx_t b = a + 1; b < n_classes; b++) {
			vector<uint8_t> positive;
			vector<double> scores;
			positive.reserve(n);
			scores.reserve(n);
			for (idx_t i = 0; i < n; i++) {
				if (labels[i] != a && labels[i] != b) {
					continue;
				}
				positive.push_back(labels[i] == a ? 1 : 0);
				auto pa = proba[i][a];
				auto pb = proba[i][b];
				auto denom = pa + pb;
				scores.push_back(denom > 0 ? pa / denom : 0.5);
			}
			sum_auc += BinaryRocAuc(positive, scores);
			n_pairs++;
		}
	}
	return sum_auc / static_cast<double>(n_pairs);
}

string NormalizeEvalMetric(const string &metric) {
	if (metric == "brier") {
		return "brier_score";
	}
	if (metric == "auc_ovr") {
		return "roc_auc_ovr";
	}
	if (metric == "auc_ovo") {
		return "roc_auc_ovo";
	}
	return metric;
}

} // namespace

double EvaluateClassificationRow(const BoostModel &model, double y, const vector<double> &features,
                                 const string &metric) {
	RequireClassification(model, metric);
	auto label = ClassificationLabel(model, y, model.n_classes, metric);
	if (metric == "accuracy") {
		auto prediction = model.Predict(features);
		if (model.task == BoostTask::BINARY) {
			prediction = prediction >= 0.5 ? 1.0 : 0.0;
		}
		return prediction == y ? 1.0 : 0.0;
	}
	if (model.task == BoostTask::BINARY) {
		auto p = model.Predict(features);
		if (metric == "logloss") {
			p = std::min(1.0 - 1e-15, std::max(1e-15, p));
			return -std::log(label ? p : 1.0 - p);
		}
		auto err = y - p;
		return err * err;
	}
	auto proba = model.PredictProba(features);
	if (metric == "logloss") {
		auto p = std::min(1.0 - 1e-15, std::max(1e-15, proba[label]));
		return -std::log(p);
	}
	D_ASSERT(metric == "brier_score");
	double loss = 0;
	for (idx_t c = 0; c < proba.size(); c++) {
		auto target = c == label ? 1.0 : 0.0;
		auto err = target - proba[c];
		loss += err * err;
	}
	return loss;
}

double EvaluateModel(const BoostModel &model, const vector<double> &y, const vector<vector<double>> &x,
                     const EvalOptions &options) {
	if (y.size() != x.size()) {
		throw InvalidInputException("duckboost: y/x row count mismatch during evaluate");
	}
	if (y.empty()) {
		throw InvalidInputException("duckboost: cannot evaluate on empty dataset");
	}
	auto metric = NormalizeEvalMetric(options.metric);
	if (metric.empty() || metric == "auto") {
		if (model.task == BoostTask::BINARY || model.task == BoostTask::MULTICLASS) {
			metric = "accuracy";
		} else {
			switch (model.loss) {
			case RegressionLoss::ABSOLUTE_ERROR:
				metric = "mae";
				break;
			case RegressionLoss::QUANTILE:
				metric = "pinball";
				break;
			case RegressionLoss::EXPECTILE:
				metric = "expectile";
				break;
			case RegressionLoss::SQUARED_ERROR:
			default:
				metric = "rmse";
				break;
			}
		}
	}

	if (metric == "rmse") {
		double sse = 0;
		for (idx_t i = 0; i < y.size(); i++) {
			auto err = model.Predict(x[i]) - y[i];
			sse += err * err;
		}
		return std::sqrt(sse / static_cast<double>(y.size()));
	}
	if (metric == "mae") {
		double sae = 0;
		for (idx_t i = 0; i < y.size(); i++) {
			sae += std::fabs(model.Predict(x[i]) - y[i]);
		}
		return sae / static_cast<double>(y.size());
	}
	if (metric == "pinball" || metric == "quantile") {
		double loss = 0;
		for (idx_t i = 0; i < y.size(); i++) {
			loss += RegressionLossValue(RegressionLoss::QUANTILE, model.objective_alpha, y[i], model.Predict(x[i]));
		}
		return loss / static_cast<double>(y.size());
	}
	if (metric == "expectile") {
		double loss = 0;
		for (idx_t i = 0; i < y.size(); i++) {
			loss += RegressionLossValue(RegressionLoss::EXPECTILE, model.objective_alpha, y[i], model.Predict(x[i]));
		}
		return loss / static_cast<double>(y.size());
	}
	if (metric == "accuracy" || metric == "logloss" || metric == "brier_score") {
		double total = 0;
		for (idx_t i = 0; i < y.size(); i++) {
			total += EvaluateClassificationRow(model, y[i], x[i], metric);
		}
		return total / static_cast<double>(y.size());
	}
	if (metric == "roc_auc_ovr") {
		return EvaluateRocAucOvr(model, y, x);
	}
	if (metric == "roc_auc_ovo") {
		return EvaluateRocAucOvo(model, y, x);
	}
	throw InvalidInputException(
	    "duckboost: unknown metric '%s' (expected auto, rmse, mae, pinball, quantile, expectile, accuracy, logloss, "
	    "brier_score, roc_auc_ovr, roc_auc_ovo)",
	    options.metric);
}

} // namespace duckboost
} // namespace duckdb
