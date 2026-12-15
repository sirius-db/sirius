// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <sirius-c/arrow.h>
#include <sirius-c/execution/execution.h>
#include <stdint.h>

/* Expected Arrow C Data layouts for the supported 64-bit targets. */
typedef char check_arrow_schema_size[sizeof(struct ArrowSchema) == 72 ? 1 : -1];
typedef char check_arrow_array_size[sizeof(struct ArrowArray) == 80 ? 1 : -1];

int sirius_test_read_arrow_batch(sirius_batch_reader* reader)
{
  struct ArrowSchema schema = {0};
  struct ArrowArray array   = {0};
  int ok = sirius_batch_reader_get_schema(reader, &schema, 0) == SIRIUS_SUCCESS && schema.release &&
           schema.n_children == 1 &&
           sirius_batch_reader_next(reader, &array, 0) == SIRIUS_SUCCESS && array.release &&
           array.n_children == 1 && array.length > 0;
  if (array.release) array.release(&array);
  if (schema.release) schema.release(&schema);
  return ok;
}
