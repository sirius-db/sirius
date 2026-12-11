// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#define _POSIX_C_SOURCE 200809L
#include <sirius-c/context/config_builder.h>
#include <sirius-c/context/context.h>
#include <sirius-c/plan/prepare.h>
#include <sirius-c/version.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(expr)                                                      \
  do {                                                                   \
    if (!(expr)) {                                                       \
      fprintf(stderr, "Failed: %s:%d: %s\n", __FILE__, __LINE__, #expr); \
      return 1;                                                          \
    }                                                                    \
  } while (0)

int main(void)
{
  sirius_context_config_builder* builder = NULL;
  sirius_context_config* config          = NULL;
  sirius_error* error                    = NULL;
  sirius_context* context                = NULL;
  CHECK(sirius_context_create(NULL, &context, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(context == NULL);
  sirius_error_destroy(error);
  sirius_context_destroy(NULL);
  sirius_bindings* bindings       = NULL;
  sirius_prepare_options* options = NULL;
  sirius_prepared_plan* prepared  = NULL;
  CHECK(sirius_bindings_local(&bindings, &error) == SIRIUS_SUCCESS);
  CHECK(bindings != NULL && error == NULL);
  options = (sirius_prepare_options*)&options; /* sentinel: the call must clear the slot */
  CHECK(sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE + 1, &options, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(options == NULL && error != NULL);
  sirius_error_destroy(error);
  CHECK(sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE, &options, &error) ==
        SIRIUS_SUCCESS);
  CHECK(options != NULL && error == NULL);
  CHECK(sirius_context_prepare(NULL, NULL, bindings, &prepared, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(prepared == NULL && error != NULL);
  sirius_error_destroy(error);
  CHECK(sirius_context_prepare_with(NULL, NULL, bindings, options, &prepared, NULL) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(prepared == NULL);
  size_t workers = 1;
  CHECK(sirius_prepared_plan_local_workers(NULL, &workers) == NULL && workers == 0);
  CHECK(sirius_prepared_plan_plan(NULL) == NULL);
  sirius_prepared_plan_destroy(NULL);
  sirius_prepare_options_destroy(options);
  sirius_bindings_destroy(bindings);
  CHECK(sirius_abi_version() == SIRIUS_ABI_VERSION);
  CHECK(sirius_context_config_builder_create(&builder, &error) == SIRIUS_SUCCESS);
  CHECK(builder != NULL && error == NULL);
  sirius_context_config_builder_retain(builder);
  sirius_context_config_builder_release(builder);
  CHECK(sirius_context_config_builder_build(builder, &config, &error) == SIRIUS_SUCCESS);
  sirius_context_config_builder_release(builder);
  sirius_context_config_retain(config);
  sirius_context_config_release(config);
  sirius_context_config_release(config);
  CHECK(sirius_context_config_builder_create(NULL, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_error_message_size(error) == strlen(sirius_error_message(error)));
  sirius_error_destroy(error);
  CHECK(sirius_context_config_builder_from_yaml("a\0b", 3, &builder, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(builder == NULL);
  sirius_error_destroy(error);
  CHECK(sirius_context_config_builder_build(NULL, &config, NULL) == SIRIUS_INVALID_ARGUMENT);
  CHECK(config == NULL);
  CHECK(sirius_context_config_builder_from_yaml("", 0, &builder, &error) ==
        SIRIUS_CONFIGURATION_IO);
  sirius_error_destroy(error);
  sirius_context_config_builder_release(NULL);
  sirius_context_config_release(NULL);
  sirius_error_destroy(NULL);
  CHECK(sirius_error_message_size(NULL) == 0);
  CHECK(strcmp(sirius_error_message(NULL), "") == 0);
  char path[] = "/tmp/sirius-c-\xff-XXXXXX";
  int fd      = mkstemp(path);
  CHECK(fd >= 0);
  CHECK(close(fd) == 0);
  FILE* file = fopen(path, "w");
  CHECK(file != NULL);
  CHECK(fputs("sirius: {}\n", file) >= 0);
  CHECK(fclose(file) == 0);
  CHECK(sirius_context_config_builder_from_yaml(path, strlen(path), &builder, &error) ==
        SIRIUS_SUCCESS);
  CHECK(unlink(path) == 0);
  CHECK(sirius_context_config_builder_build(builder, &config, &error) == SIRIUS_SUCCESS);
  sirius_context_config_builder_release(builder);
  sirius_context_config_release(config);
  file = fopen(path, "w");
  CHECK(file != NULL);
  CHECK(fputs("sirius: [\n", file) >= 0);
  CHECK(fclose(file) == 0);
  CHECK(sirius_context_config_builder_from_yaml(path, strlen(path), &builder, &error) ==
        SIRIUS_MALFORMED_YAML);
  CHECK(builder == NULL);
  sirius_error_destroy(error);
  file = fopen(path, "w");
  CHECK(file != NULL);
  CHECK(fputs("sirius: {unknown_setting: true}\n", file) >= 0);
  CHECK(fclose(file) == 0);
  CHECK(sirius_context_config_builder_from_yaml(path, strlen(path), &builder, &error) ==
        SIRIUS_INVALID_CONFIGURATION);
  sirius_error_destroy(error);
  CHECK(unlink(path) == 0);
  return 0;
}
