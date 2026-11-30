import unittest
from datetime import date

from app.domain import rules
from app.domain.models import LeaveInput

TODAY = date(2026, 11, 30)


def check(**kw):
    base = dict(employee_id="E101", leave_type="sick", start_date=date(2026, 12, 7), days=1)
    avail = kw.pop("available", 8)
    dup = kw.pop("duplicate", False)
    base.update(kw)
    return rules.validate(LeaveInput(**base), today=TODAY, available=avail, duplicate=dup)


def codes(r):
    return [v.code for v in r.violations]


class RuleTests(unittest.TestCase):
    def test_sick_up_to_two_days_is_submitted(self):
        for d in (1, 2):
            self.assertEqual(check(days=d).status, "SUBMITTED")

    def test_sick_more_than_two_days_needs_medical_review(self):
        for d in (3, 8):
            self.assertEqual(check(days=d).status, "PENDING_MEDICAL_DOC_REVIEW")

    def test_other_types_never_need_medical_review(self):
        self.assertEqual(check(leave_type="annual", days=5, available=14).status, "SUBMITTED")

    def test_days_must_be_positive_whole(self):
        for bad in (0, -1, 2.5):
            self.assertIn(rules.DAYS_NOT_POSITIVE_WHOLE, codes(check(days=bad)), bad)

    def test_days_cannot_exceed_balance(self):
        self.assertIn(rules.DAYS_EXCEED_BALANCE, codes(check(days=9, available=8)))
        self.assertTrue(check(days=8, available=8).ok)  # exactly the balance is fine

    def test_zero_balance(self):
        self.assertIn(rules.DAYS_EXCEED_BALANCE, codes(check(leave_type="casual", days=1, available=0)))

    def test_past_date_rejected_today_allowed(self):
        self.assertIn(rules.START_DATE_PAST, codes(check(start_date=date(2026, 11, 29))))
        self.assertTrue(check(start_date=TODAY).ok)

    def test_duplicate_rejected(self):
        self.assertIn(rules.DUPLICATE_REQUEST, codes(check(duplicate=True)))

    def test_unsupported_leave_type(self):
        self.assertIn(rules.UNSUPPORTED_LEAVE_TYPE, codes(check(leave_type="maternity", available=None)))

    def test_casual_cap(self):
        self.assertIn(rules.CASUAL_CAP_EXCEEDED, codes(check(leave_type="casual", days=4, available=6)))
        self.assertTrue(check(leave_type="casual", days=3, available=6).ok)

    def test_partial_input_still_validates_known_fields(self):
        r = rules.validate(LeaveInput("E101", "casual", None, 50), today=TODAY, available=4, duplicate=False)
        self.assertEqual(codes(r), [rules.DAYS_EXCEED_BALANCE])
        self.assertIsNone(r.status)  # incomplete -> no status yet


if __name__ == "__main__":
    unittest.main()
