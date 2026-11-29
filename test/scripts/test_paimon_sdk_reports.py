#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

from io import StringIO
import unittest
import xml.etree.ElementTree as ET

from run_paimon_sdk_tests import verify_reports


DISCOVERY = (
    "<MatchingTests><TestCase><Name>native reader</Name></TestCase></MatchingTests>"
)
ASSERTIONS = (
    '<OverallResults successes="1" failures="0" expectedFailures="0" skips="0"/>'
)
EXECUTION = f"""<Catch2TestRun>
<TestCase name="native reader"><OverallResult success="true" skips="0"/></TestCase>
{ASSERTIONS}
<OverallResultsCases successes="1" failures="0" expectedFailures="0" skips="0"/>
</Catch2TestRun>"""


class PaimonSdkReportsTest(unittest.TestCase):
    def verify(
        self, discovery=DISCOVERY, execution=EXECUTION, minimum=1, required=frozenset()
    ):
        return verify_reports(
            StringIO(discovery), StringIO(execution), minimum, required
        )

    def test_matching_pass(self):
        self.assertEqual(1, self.verify(required={"native reader"}))

    def test_required_case_cannot_be_replaced(self):
        with self.assertRaisesRegex(ValueError, "required Catch2 cases"):
            self.verify(required={"other reader"})

    def test_empty_or_short_discovery(self):
        with self.assertRaises(ValueError):
            self.verify(discovery="<MatchingTests/>")
        with self.assertRaises(ValueError):
            self.verify(minimum=2)

    def test_different_or_duplicate_cases(self):
        with self.assertRaises(ValueError):
            self.verify(execution=EXECUTION.replace("native reader", "other reader"))
        with self.assertRaises(ValueError):
            self.verify(
                discovery=DISCOVERY.replace(
                    "</MatchingTests>",
                    "<TestCase><Name>native reader</Name></TestCase></MatchingTests>",
                )
            )

    def test_failure_or_skip_with_successful_totals(self):
        for bad_outcome in ('success="false" skips="0"', 'success="true" skips="1"'):
            with self.subTest(bad_outcome=bad_outcome):
                with self.assertRaises(ValueError):
                    self.verify(
                        execution=EXECUTION.replace(
                            'success="true" skips="0"', bad_outcome
                        )
                    )

    def test_missing_totals_and_truncated_output(self):
        with self.assertRaises(ValueError):
            self.verify(
                execution=EXECUTION.replace("OverallResultsCases", "OverallResults")
            )
        with self.assertRaises(ET.ParseError):
            self.verify(execution=EXECUTION.removesuffix("</Catch2TestRun>"))

    def test_incomplete_or_failed_assertion_summary(self):
        for bad_summary in (
            "",
            ASSERTIONS + ASSERTIONS,
            ASSERTIONS.replace('successes="1"', 'successes="0"'),
            ASSERTIONS.replace('successes="1"', 'successes="missing"'),
            ASSERTIONS.replace('failures="0"', 'failures="1"'),
            ASSERTIONS.replace('expectedFailures="0"', 'expectedFailures="1"'),
            ASSERTIONS.replace('skips="0"', 'skips="1"'),
        ):
            with self.subTest(summary=bad_summary):
                with self.assertRaises(ValueError):
                    self.verify(execution=EXECUTION.replace(ASSERTIONS, bad_summary))
