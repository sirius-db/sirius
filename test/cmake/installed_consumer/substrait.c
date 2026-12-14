// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "substrait_fixture.h"

#include <sirius-c/plan/plan.h>
#include <stdio.h>

// Keep cleanup from pulling the plan builder's archive member into the link.
#pragma weak sirius_plan_release

int main(void)
{
  sirius_plan* plan = NULL;
  const sirius_status status =
    sirius_plan_from_substrait(substrait_scan_bytes, sizeof(substrait_scan_bytes), &plan, NULL);
  if (status != SIRIUS_SUCCESS || plan == NULL) {
    fprintf(stderr, "Substrait import failed (status %d)\n", (int)status);
    return 1;
  }
  if (sirius_plan_release == NULL) {
    fputs("Substrait plan release symbol is missing\n", stderr);
    return 1;
  }
  sirius_plan_release(plan);
  return 0;
}
