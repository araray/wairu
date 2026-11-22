import pytest

from wairu.sessions.schedule_rules import ScheduleRule, scheduled_time


def test_interval_coalescing_stays_on_the_original_anchor():
    anchor = scheduled_time("2027-01-01T00:00:00Z")
    rule = ScheduleRule.parse("2027-01-01T01:00:00+01:00", 60, None, None, None)
    assert rule.first(anchor - 1) == anchor
    assert rule.coalesce(anchor, anchor + 125) == (anchor + 120, 2)
    assert rule.preview(anchor + 126) == ["2027-01-01T00:03:00Z", "2027-01-01T00:04:00Z", "2027-01-01T00:05:00Z"]


def test_daily_calendar_skips_spring_gap_and_uses_first_fall_fold():
    rule = ScheduleRule.parse(None, None, "02:30", "Europe/Paris", None)
    spring = scheduled_time("2027-03-27T00:00:00Z")
    assert rule.preview(spring) == ["2027-03-27T01:30:00Z", "2027-03-29T00:30:00Z", "2027-03-30T00:30:00Z"]
    assert rule.coalesce(rule.first(spring), scheduled_time("2027-03-29T12:00:00Z")) == (
        scheduled_time("2027-03-29T00:30:00Z"), 1,
    )
    fall = scheduled_time("2027-10-31T00:00:00Z")
    assert rule.preview(fall) == ["2027-10-31T00:30:00Z", "2027-11-01T01:30:00Z", "2027-11-02T01:30:00Z"]
    assert rule.first(scheduled_time("2027-10-31T00:31:00Z")) == scheduled_time("2027-11-01T01:30:00Z")


def test_weekly_preview_and_once_exhaustion():
    weekly = ScheduleRule.parse(None, None, "02:30", "Europe/Paris", "Sun")
    assert weekly.preview(scheduled_time("2027-03-27T12:00:00Z"), 2) == [
        "2027-04-04T00:30:00Z", "2027-04-11T00:30:00Z",
    ]
    once = ScheduleRule.parse("2027-01-01T00:00:00Z", None, None, None, None)
    assert once.preview(once.anchor_utc) == ["2027-01-01T00:00:00Z"]
    assert once.preview(once.anchor_utc + 1) == []


@pytest.mark.parametrize("options", [
    (None, None, "25:00", "UTC", None),
    (None, None, "00:00", "missing-zone", None),
    (None, None, "00:00", "UTC", "friday"),
    ("2027-01-01T00:00:00", None, None, None, None),
    ("2027-01-01T00:00:00.5Z", None, None, None, None),
    ("2027-01-01T00:00:00Z", 0, None, None, None),
    ("2027-01-01T00:00:00Z", 60, "09:00", "UTC", None),
])
def test_invalid_rules_are_refused(options):
    with pytest.raises(ValueError):
        ScheduleRule.parse(*options)
