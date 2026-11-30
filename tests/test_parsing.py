import unittest
from datetime import date

from app.domain.parsing import coerce_days, normalize_leave_type, parse_date_text

MON = date(2026, 11, 30)  # Monday


class ParsingTests(unittest.TestCase):
    def test_relative_dates(self):
        cases = {"today": MON, "tomorrow": date(2026, 12, 1), "next Monday": date(2026, 12, 7),
                 "monday": date(2026, 12, 7), "this monday": MON, "next friday": date(2026, 12, 4),
                 "on Wednesday": date(2026, 12, 2)}
        for text, expected in cases.items():
            self.assertEqual(parse_date_text(text, MON), expected, text)

    def test_absolute_dates(self):
        cases = {"2026-12-07": date(2026, 12, 7), "07/12/2026": date(2026, 12, 7),
                 "7 Dec": date(2026, 12, 7), "December 7th": date(2026, 12, 7),
                 "5 Jan": date(2027, 1, 5), "7 December 2026": date(2026, 12, 7)}
        for text, expected in cases.items():
            self.assertEqual(parse_date_text(text, MON), expected, text)

    def test_garbage_is_none(self):
        for text in ("", None, "soon", "next week", "2026-02-31", "31/02/2026", "banana"):
            self.assertIsNone(parse_date_text(text, MON), text)

    def test_days(self):
        self.assertEqual(coerce_days("3"), 3)
        self.assertEqual(coerce_days(2.0), 2)
        self.assertEqual(coerce_days("three"), 3)
        self.assertEqual(coerce_days(2.5), 2.5)  # kept so the whole-number rule can reject it
        for bad in (None, "many", True, "nan", "inf"):
            self.assertIsNone(coerce_days(bad))

    def test_leave_type(self):
        self.assertEqual(normalize_leave_type("Sick Leave"), "sick")
        self.assertEqual(normalize_leave_type("CL"), "casual")
        self.assertEqual(normalize_leave_type("Maternity"), "maternity")
        self.assertIsNone(normalize_leave_type("  "))

    def test_leave_type_plural_and_suffix_aliases(self):
        # Task 1 review: missing alias normalisation. Plurals/suffixes must not become "unsupported".
        for raw, expected in {"sick leaves": "sick", "Casual Days": "casual", "annual leave.": "annual",
                              "PTO": "annual", "maternity leave": "maternity"}.items():
            self.assertEqual(normalize_leave_type(raw), expected, raw)


if __name__ == "__main__":
    unittest.main()
