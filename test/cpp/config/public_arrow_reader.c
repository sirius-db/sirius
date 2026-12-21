// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#if defined(__has_include)
#if __has_include(<arrow/c/abi.h>)
#include <arrow/c/abi.h>
#endif
#endif
#include <sirius-c/execution/execution.h>
#include <stddef.h>
#include <stdint.h>

/* Expected Arrow C Data layouts for the supported 64-bit targets. */
typedef char check_arrow_schema_size[sizeof(struct ArrowSchema) == 72 ? 1 : -1];
typedef char check_arrow_array_size[sizeof(struct ArrowArray) == 80 ? 1 : -1];

typedef char check_arrow_stream_size[sizeof(struct ArrowArrayStream) == 40 ? 1 : -1];

int sirius_test_read_arrow_batch(sirius_batch_reader** native_reader)
{
  struct ArrowArrayStream stream = {0};
  if (sirius_batch_reader_into_arrow_stream(native_reader, &stream, NULL) != SIRIUS_SUCCESS) {
    return 0;
  }
  struct ArrowArrayStream* reader = &stream;
  struct ArrowSchema schema       = {0};
  struct ArrowArray array         = {0};
  int ok = sizeof(ARROW_STATISTICS_KEY_ROW_COUNT_EXACT) == sizeof("ARROW:row_count:exact") &&
           reader->get_schema(reader, &schema) == 0 && schema.release && schema.n_children == 1 &&
           reader->get_next(reader, &array) == 0 && array.release && array.n_children == 1 &&
           array.length > 0;
  reader->release(reader);
  ok = ok && !reader->release && schema.children[0]->format && array.children[0]->length > 0;
  if (array.release) array.release(&array);
  if (schema.release) schema.release(&schema);
  return ok;
}
