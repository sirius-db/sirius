// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <sirius-c/arrow.h>
#include <stdint.h>

/* Expected Arrow C Data layouts for the supported 64-bit targets. */
typedef char check_arrow_schema_size[sizeof(struct ArrowSchema) == 72 ? 1 : -1];
typedef char check_arrow_array_size[sizeof(struct ArrowArray) == 80 ? 1 : -1];

typedef char check_arrow_stream_size[sizeof(struct ArrowArrayStream) == 40 ? 1 : -1];

int sirius_test_read_arrow_batch(struct ArrowArrayStream* reader)
{
  struct ArrowSchema schema = {0};
  struct ArrowArray array   = {0};
  int ok = reader->get_schema(reader, &schema) == 0 && schema.release && schema.n_children == 1 &&
           reader->get_next(reader, &array) == 0 && array.release && array.n_children == 1 &&
           array.length > 0;
  reader->release(reader);
  ok = ok && !reader->release && schema.children[0]->format && array.children[0]->length > 0;
  if (array.release) array.release(&array);
  if (schema.release) schema.release(&schema);
  return ok;
}
