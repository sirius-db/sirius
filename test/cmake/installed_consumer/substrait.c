// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <sirius-c/plan/plan.h>

int main(void)
{
  sirius_plan* plan = NULL;
  return sirius_plan_from_substrait(NULL, 0, &plan, NULL) != SIRIUS_INVALID_ARGUMENT;
}
