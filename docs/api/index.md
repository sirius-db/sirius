# Sirius C++ API

Sirius is a GPU-native analytics engine. This reference documents its public C++
API.

## Getting started

The fallible operations shown below report errors through
`std::expected<T, sirius::Error>`. Factory methods return allocation failures as
`ErrorCode::allocation_failure`. If only copying a failure's diagnostic fails, the error keeps
its category and has an empty message. The default constructors of the builders and of the
object-store registry may throw.
Constructing an argument, such as a filesystem path, can also throw before entering a factory.
The public API therefore requires C++23 and standard-library support for
`std::expected`; the object-store builder and registry also use its monadic operations
(`__cpp_lib_expected >= 202211L`).

- @ref sirius::Context "Engine context" owns an initialized engine. Only one active engine per process is supported.
- @ref sirius::ContextConfigBuilder "Configuration builder" assembles settings from defaults or YAML.
- @ref sirius::ContextConfig "Context configuration" holds an immutable, validated configuration.
- @ref sirius::ObjectStoreConfigBuilder "Object-store configuration builder" assembles the settings of one object store.
- @ref sirius::ObjectStoreConfig "Object-store configuration" holds an immutable, validated set of those settings.
- @ref sirius::ObjectStoreRegistry "Object-store registry" maps URI prefixes to object-store configurations.
- @ref sirius::Schema "Schemas" define column names, types, and nullability.
- @ref sirius::Plan "Physical plans" describe typed scans and filters without creating a context.
- @ref sirius::PreparedPlan "Prepared plans" bind a plan to an engine for a single run.
- @ref sirius::Execution "Executions" report completion and row and batch counts.
- @ref sirius::Error "Errors" describe failures returned by the API.

The API is under active development. These pages describe the headers on the
repository's default branch; they do not promise ABI stability.

## Construct a physical plan {#cpp_plan_construction}

This example describes a Parquet scan and a filter on its first column. The caller supplies
the schema for the local file or S3 object. Construction does not open the source or initialize a GPU.

```cpp
#include <sirius/plan/plan.hpp>
#include <utility>

std::expected<sirius::Plan, sirius::Error> make_plan()
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, false}};
  auto schema = Schema::create(fields);
  if (!schema) return std::unexpected(std::move(schema).error());
  auto scan = PlanNode::scan_parquet("data.parquet", *schema);
  if (!scan) return std::unexpected(std::move(scan).error());
  auto id = scan->column(0);
  if (!id) return std::unexpected(std::move(id).error());
  auto ten = Expression::literal_int64(10);
  if (!ten) return std::unexpected(std::move(ten).error());
  auto predicate = id->compare(Comparison::greater, *ten);
  if (!predicate) return std::unexpected(std::move(predicate).error());
  auto filtered = scan->filter(*predicate);
  if (!filtered) return std::unexpected(std::move(filtered).error());
  return Plan::from_root(*filtered);
}
```

If the caller already has a serialized Substrait protobuf plan, pass its bytes to
sirius::Plan::from_substrait(). The factory returns an owned plan that can be
inspected with `root()` or `describe()` before creating a context. It supports
one local Parquet scan with nullable i64 columns and comparison filters. Set both
byte-range fields (`start` and `length`) to zero for a whole-file scan.

## Prepare and run the plan

The following example uses `make_plan()` above to count rows where `id > 10`.
Use a local `data.parquet` with a `REQUIRED INT64` column named `id`. An optional
column fails the schema check even if it contains no nulls. Preparation
resolves relative paths against the current working directory. It currently
supports a local Parquet scan with optional filters and rejects S3 sources.

Build the configuration from defaults or load settings with
sirius::ContextConfigBuilder::from_yaml(). Building the configuration requires
no GPU. Creating the context checks GPU availability and capacity.

```cpp
#include <sirius/context/config_builder.hpp>
#include <sirius/context/context.hpp>

#include <iostream>

std::expected<sirius::ExecutionReport, sirius::Error> run()
{
  using namespace sirius;
  auto plan = make_plan();
  if (!plan) return std::unexpected(std::move(plan).error());
  auto config = ContextConfigBuilder{}.build();
  if (!config) return std::unexpected(std::move(config).error());
  auto context = Context::create(*config);
  if (!context) return std::unexpected(std::move(context).error());

  auto prepared = (*context)->prepare(*plan, Bindings::local());
  if (!prepared) return std::unexpected(std::move(prepared).error());
  auto started = std::move(*prepared).start();
  if (!started) return std::unexpected(std::move(started).error());
  return std::move(started->execution).wait();
}

int main()
{
  auto report = run();
  if (!report) {
    std::cerr << report.error().message << '\n';
    return 1;
  }
  std::cout << report->rows << " rows in " << report->batches << " batches\n";
}
```

By default, preparation leaves the file unopened. To check the schema early,
pass `PrepareOptions::defaults().with_source_check(SourceCheck::at_prepare)`
as the third argument to sirius::Context::prepare_with(). Execution checks the
schema again when it opens the file.

sirius::PreparedPlan::start() consumes the prepared plan and reports failures
to lower or dispatch it. sirius::Execution::wait() consumes the execution and
reports admission, file-open, or query errors. On success, the
@ref sirius::ExecutionReport "execution report" counts the rows and batches
that passed the filter. Sirius currently discards each output batch after
counting it, so `started->outputs` is empty.

Both the prepared plan and the execution keep the engine alive after the
context is destroyed. Release both before creating another context in the same
process. Destroying an execution without waiting requests
cancellation and blocks until the execution finishes.

## More documentation

- [Build and development guide](https://github.com/sirius-db/sirius/blob/main/docs/DEVELOPMENT.md)
- [Engine architecture](https://github.com/sirius-db/sirius/tree/main/docs/super-sirius)
- [Sirius on GitHub](https://github.com/sirius-db/sirius)

## Binary compatibility

The C++ configuration, context, plan, execution, and object-store classes are header-only wrappers over
the public C ABI.
Their standard-library objects are created and destroyed by the application's
C++ toolchain. Link `sirius::sirius` (or `sirius::sirius_static`) and enable C++23
on your target:

```cmake
target_link_libraries(my_app PRIVATE sirius::sirius)
target_compile_features(my_app PRIVATE cxx_std_23)
```
