# Sirius C++ API

Sirius is a GPU-native analytics engine. This reference documents its public C++
API.

## Getting started

New fallible public C++ operations report errors through
`std::expected<T, sirius::Error>`. Factory methods return allocation failures as
`ErrorCode::allocation_failure`; the default constructors of the builders and of the
object-store registry may throw.
The public API therefore requires C++23 and standard-library support for
`std::expected`; the object-store builder and registry also use its monadic operations
(`__cpp_lib_expected >= 202211L`).

- @ref sirius::Context "Engine context" owns an initialized engine. Only one active context per process is supported.
- @ref sirius::ContextConfigBuilder "Configuration builder" assembles settings from defaults or YAML.
- @ref sirius::ContextConfig "Context configuration" holds an immutable, validated configuration.
- @ref sirius::ObjectStoreConfigBuilder "Object-store configuration builder" assembles the settings of one object store.
- @ref sirius::ObjectStoreConfig "Object-store configuration" holds an immutable, validated set of those settings.
- @ref sirius::ObjectStoreRegistry "Object-store registry" maps URI prefixes to object-store configurations.
- @ref sirius::Error "Errors" describe failures returned by the API.

The API is under active development. These pages describe the headers on the
repository's default branch; they do not promise ABI stability.

## More documentation

- [Build and development guide](https://github.com/sirius-db/sirius/blob/main/docs/DEVELOPMENT.md)
- [Engine architecture](https://github.com/sirius-db/sirius/tree/main/docs/super-sirius)
- [Sirius on GitHub](https://github.com/sirius-db/sirius)

## Binary compatibility

The C++ configuration, context and object-store classes are header-only wrappers over the
public C ABI.
Their standard-library objects are created and destroyed by the application's
C++ toolchain. Link `sirius::sirius` (or `sirius::sirius_static`) and enable C++23
on your target:

```cmake
target_link_libraries(my_app PRIVATE sirius::sirius)
target_compile_features(my_app PRIVATE cxx_std_23)
```

Preparing arguments may also throw before a factory is called.
