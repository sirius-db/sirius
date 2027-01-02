from datetime import date
from decimal import Decimal
import unittest

from experimental.starrocks.integration.oracle import compare, mysql_rows


class OracleTests(unittest.TestCase):
    def test_result_identity_when_a_statement_is_required(self):
        xml = '<resultset statement="SELECT 2 &gt; 1 "><row><field>1</field></row></resultset>'
        self.assertEqual(mysql_rows(xml, statement="SELECT 2 > 1"), [("1",)])
        for result in (xml, "<resultset/>"):
            with self.assertRaisesRegex(ValueError, "different statement"):
                mysql_rows(result, statement="SELECT 1")

    def test_mysql_xml_preserves_nulls_and_escapes(self):
        xml = """<resultset xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
        <row><field xsi:nil="true"/><field>NULL</field><field/>
        <field>a&amp;b&#9;c</field></row></resultset>"""
        rows = mysql_rows(xml)
        self.assertEqual(rows, [(None, "NULL", "", "a&b\tc")])
        with self.assertRaises(AssertionError):
            compare([("NULL", None, "", "a&b\tc")], rows)

    def test_empty_result_requires_a_resultset(self):
        compare([], mysql_rows("<resultset/>"))
        for bad in ("", "<error/>", "ERROR 1105", "<resultset>"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mysql_rows(bad)

    def test_unordered_keeps_duplicates_and_types(self):
        compare([(1,), (2,), (1,)], [("2",), ("1",), ("1",)])
        for wrong in ([("2",), ("2",), ("1",)], [("1",), ("2",)], [("stub",)] * 3):
            with self.assertRaises(AssertionError):
                compare([(1,), (2,), (1,)], wrong)
        with self.assertRaises(AssertionError):
            compare([("01",)], [("1",)])
        with self.assertRaises(AssertionError):
            compare([(1,)], [("1", "2")])

    def test_order_only_within_ties_can_change(self):
        expected = [(2, "a"), (2, "b"), (1, "c")]
        actual = [("2", "b"), ("2", "a"), ("1", "c")]
        compare(expected, actual, order=(0,))
        with self.assertRaises(AssertionError):
            compare(expected, actual[::-1], order=(0,))

    def test_profit_by_nation_and_descending_year(self):
        expected = [("A", 1998, Decimal("1.21")), ("A", 1997, Decimal("1.20"))]
        rows = [("A", "1998", "1.21"), ("A", "1997", "1.2")]
        compare(expected, rows, (0, 1))
        for bad in (rows[::-1], [rows[0], ("A", "1997", "1.2001")]):
            with self.assertRaises(AssertionError):
                compare(expected, bad, (0, 1))

    def test_numeric_tolerance_only_for_float_columns(self):
        compare(
            [(date(2026, 1, 1), Decimal("1.20"), 1.0, 0.0)],
            [("2026-01-01", "1.2", "1.0000000001", "1e-13")],
        )
        for expected, wrong in (
            (Decimal("1.2"), "1.2000000001"),
            (2**60, str(2**60 + 1)),
            (2.0, "2.01"),
            (1.0, "nan"),
        ):
            with self.assertRaises(AssertionError):
                compare([(expected,)], [(wrong,)])

    def test_tolerance_does_not_reuse_a_matching_row(self):
        compare([(1.0,)] * 1200, [("1.0",)] * 1200)
        compare([(1.0,), (1.0000000015,)], [("0.9999999995",), ("1.0000000008",)])
        with self.assertRaises(AssertionError):
            compare([(1.0,), (1.0,)], [("1.0000000001",), ("9",)])
