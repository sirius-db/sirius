// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "substrait_fixture.h"

#include <sirius-c/plan/plan.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition)) {                                               \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      failure = __LINE__;                                             \
      goto cleanup;                                                   \
    }                                                                 \
  } while (0)

// Called by the Catch2 integration test; this translation unit is compiled as C99.
int sirius_test_c_substrait(void)
{
  int failure = 0;
  uint8_t bytes[sizeof(substrait_scan_bytes)];
  sirius_plan* plan      = NULL;
  sirius_plan_node* root = NULL;
  sirius_error* error    = NULL;
  sirius_field field;
  const uint8_t malformed[]   = {0xff};
  const uint8_t unsupported[] = {0x32, 0x00};  // Valid protobuf without a relation.
  const uint8_t* invalid[]    = {NULL, bytes, malformed, unsupported};
  const size_t sizes[]        = {1, 0, sizeof(malformed), sizeof(unsupported)};
  size_t i;
  int diagnostic;

  memcpy(bytes, substrait_scan_bytes, sizeof(bytes));
  CHECK(sirius_plan_from_substrait(bytes, sizeof(bytes), &plan, &error) == SIRIUS_SUCCESS);
  CHECK(plan != NULL && error == NULL);
  memset(bytes, 0xff, sizeof(bytes));
  root = sirius_plan_root(plan);
  CHECK(root != NULL);
  sirius_plan_node_retain(root);
  sirius_plan_retain(plan);
  sirius_plan_release(plan);
  CHECK(strstr(sirius_plan_describe(plan), "/does-not-exist/sirius orders.parquet") != NULL);
  sirius_plan_release(plan);
  plan = NULL;
  CHECK(sirius_plan_node_get_kind(root) == SIRIUS_NODE_FILTER);
  CHECK(sirius_plan_node_input(root) != NULL);
  CHECK(sirius_plan_node_get_kind(sirius_plan_node_input(root)) == SIRIUS_NODE_PARQUET_SCAN);
  CHECK(sirius_schema_field_count(sirius_plan_node_schema(root)) == 1);
  CHECK(sirius_schema_field(sirius_plan_node_schema(root), 0, &field, NULL) == SIRIUS_SUCCESS);
  CHECK(field.name_size == 2 && memcmp(field.name, "id", 2) == 0);
  CHECK(field.type == SIRIUS_TYPE_INT64 && field.nullable == SIRIUS_FIELD_NULLABLE);

  for (i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    for (diagnostic = 0; diagnostic != 2; ++diagnostic) {
      plan = (sirius_plan*)(uintptr_t)1;
      CHECK(sirius_plan_from_substrait(invalid[i], sizes[i], &plan, diagnostic ? &error : NULL) ==
            SIRIUS_INVALID_ARGUMENT);
      CHECK(plan == NULL);
      if (diagnostic) {
        CHECK(error != NULL);
        CHECK(sirius_error_message_size(error) > 0);
        CHECK(sirius_error_message(error)[0] != '\0');
        sirius_error_destroy(error);
        error = NULL;
      }
    }
  }
  CHECK(sirius_plan_from_substrait(NULL, 0, &plan, &error) == SIRIUS_INVALID_ARGUMENT);
  CHECK(plan == NULL && error != NULL);
  sirius_error_destroy(error);
  error = NULL;
  CHECK(
    sirius_plan_from_substrait(substrait_scan_bytes, sizeof(substrait_scan_bytes), NULL, &error) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(error != NULL && sirius_error_message_size(error) > 0);
  sirius_error_destroy(error);
  error = NULL;
  CHECK(
    sirius_plan_from_substrait(substrait_scan_bytes, sizeof(substrait_scan_bytes), NULL, NULL) ==
    SIRIUS_INVALID_ARGUMENT);
  CHECK(sirius_plan_from_substrait(
          substrait_scan_bytes, sizeof(substrait_scan_bytes), &plan, NULL) == SIRIUS_SUCCESS);
  CHECK(plan != NULL);

cleanup:
  sirius_error_destroy(error);
  if (plan != (sirius_plan*)(uintptr_t)1) sirius_plan_release(plan);
  sirius_plan_node_release(root);
  return failure;
}
