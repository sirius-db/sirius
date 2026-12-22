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
- @ref sirius::BatchReader "Batch readers" return materialized Arrow batches in host memory.
- @ref sirius::Error "Errors" describe failures returned by the API.

The API is under active development. These pages describe the headers on the
repository's default branch; they do not promise ABI stability.

## Construct a physical plan {#cpp_plan_construction}

This example describes a Parquet scan and a filter on its first column. The caller supplies
the schema for the local file or S3 object. Construction does not open the source or initialize a GPU.
To make the plan executable, call sirius::Relation::output() on the filtered
relation and use the named output as the plan root.

```cpp
#include <sirius/plan/plan.hpp>
#include <utility>

std::expected<sirius::Plan, sirius::Error> make_plan()
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, false}};
  auto schema = Schema::create(fields);
  if (!schema) return std::unexpected(std::move(schema).error());
  auto scan = Relation::scan_parquet("data.parquet", *schema);
  if (!scan) return std::unexpected(std::move(scan).error());
  auto id = scan->column(0);
  if (!id) return std::unexpected(std::move(id).error());
  auto ten = Expression::literal_int64(10);
  if (!ten) return std::unexpected(std::move(ten).error());
  auto predicate = id->compare(Comparison::greater, *ten);
  if (!predicate) return std::unexpected(std::move(predicate).error());
  auto filtered = scan->filter(*predicate);
  if (!filtered) return std::unexpected(std::move(filtered).error());
  auto output = filtered->output("result");
  if (!output) return std::unexpected(std::move(output).error());
  return Plan::from_root(*output);
}
```

If the caller already has a serialized Substrait protobuf plan, pass its bytes to
sirius::Plan::from_substrait(). The factory returns an owned plan that can be
inspected with `root()` or `describe()` before creating a context. To run it, use
`Relation::from_node(imported.root())`, attach an explicit output, and build the executable plan. It supports
one local Parquet scan with nullable i64 columns and comparison filters. Set both
byte-range fields (`start` and `length`) to zero for a whole-file scan.

## Prepare and run the plan

The following example uses `make_plan()` above to read rows where `id > 10`.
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
  auto report = std::move(started->execution).wait();
  if (!report) return std::unexpected(std::move(report).error());

  if (started->output) {
    for (;;) {
      auto batch = started->output->next();
      if (!batch) return std::unexpected(std::move(batch).error());
      if (!*batch) break;
      std::cout << "Batch of " << (*batch)->array().length << " rows\n";
    }
  }
  return report;
}

int main()
{
  auto report = run();
  if (!report) {
    std::cerr << report.error().message << '\n';
    return 1;
  }
  std::cout << report->output_name() << " has " << report->rows() << " rows in "
            << report->batches() << " batches\n";
}
```

By default, preparation leaves the file unopened. To check the schema early,
pass `PrepareOptions::defaults().with_source_check(SourceCheck::at_prepare)`
as the third argument to sirius::Context::prepare_with(). Execution checks the
schema again when it opens the file.

sirius::PreparedPlan::start() consumes the prepared plan and reports failures
to lower or dispatch it. sirius::Execution::wait() consumes the execution and
reports admission, file-open, or query errors. On success, the
@ref sirius::ExecutionReport "execution report" gives the output name, row count,
and number of nonempty batches.

## Read Arrow results

By default, Sirius materializes the result in host memory. `start()` returns
one reader in `started->output` even when no rows match. It combines results
across GPUs without guaranteeing row order. You can wait before
reading, as above, or call sirius::BatchReader::next() directly. The first
read waits for execution to finish. A successful read returns either an owned
@ref sirius::RecordBatch "record batch" or an empty optional at end of output.

sirius::RecordBatch::array() borrows the Arrow array until the batch is moved,
released, or destroyed. In the example, the borrow ends with each loop iteration.
To transfer ownership, call sirius::RecordBatch::release(). The recipient must
release the array through its callback.

To interpret the buffers, call sirius::BatchReader::get_schema() with an empty `ArrowSchema`.
The schema is available before the first read. After a successful call,
release it with `schema.release(&schema)` when done.

To hand the remaining batches to an Arrow consumer, move the reader into
sirius::BatchReader::into_arrow_stream(). The consumer must release the
returned `ArrowArrayStream` and each schema and array it exports through
their individual release callbacks.

For counts only, pass `PrepareOptions::defaults().with_output_delivery(OutputDelivery::discard)`
to `prepare_with()`. Keep the named output in the plan. This skips Arrow
conversion and leaves `started->output` empty.

Prepared plans, executions, readers, and exported streams keep the engine alive.
Release them and the context before creating another context in the same
process, even after reading the last batch. Individual record batches can
outlive the engine.
Destroying a still-running execution requests cancellation and blocks until
the worker exits.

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
