#define DUCKDB_EXTENSION_MAIN

#include "duckboost_extension.hpp"
#include "duckboost_agent_guide.hpp"
#include "duckboost/functions.hpp"
#include "duckboost/raw_pipeline.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"

namespace duckdb {

static void AgentGuide(DataChunk &args, ExpressionState &, Vector &result) {
	result.Reference(Value(DUCKBOOST_AGENT_GUIDE), count_t(args.size()));
}

static void LoadInternal(ExtensionLoader &loader) {
	loader.SetDescription("Train and score boosted trees in SQL. Read the guide with SELECT duckboost_agent_guide();");
	CreateScalarFunctionInfo guide(ScalarFunction("duckboost_agent_guide", {}, LogicalType::VARCHAR, AgentGuide));
	FunctionDescription description;
	description.description = "Return the duckboost AGENTS.md guide bundled with this build as Markdown.";
	description.examples = {"SELECT duckboost_agent_guide();"};
	guide.descriptions.push_back(std::move(description));
	loader.RegisterFunction(std::move(guide));

	duckboost::RegisterDuckBoostFunctions(loader);
	duckboost::RegisterIntervalFunctions(loader);
	duckboost::RegisterRawFunctions(loader);
}

void DuckboostExtension::Load(ExtensionLoader &loader) {
	LoadInternal(loader);
}

std::string DuckboostExtension::Name() {
	return "duckboost";
}

std::string DuckboostExtension::Version() const {
	return DefaultVersion();
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(duckboost, loader) {
	duckdb::LoadInternal(loader);
}
}
