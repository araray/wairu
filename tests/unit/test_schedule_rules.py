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


def calendar_rule(*, cron=None, zone=None, rrule=None):
    return ScheduleRule.parse(None, None, None, zone, None, cron=cron, rrule=rrule)


def test_cron_day_selectors_and_steps_keep_original_vixie_flags():
    floor = scheduled_time("2027-01-01T00:00:00Z")
    union = calendar_rule(cron="5-35/15 9 13 JAN FRI", zone="UTC")
    assert union.preview(floor, 4) == [
        "2027-01-01T09:05:00Z", "2027-01-01T09:20:00Z", "2027-01-01T09:35:00Z", "2027-01-08T09:05:00Z",
    ]
    assert union.first(scheduled_time("2027-01-12T10:00:00Z")) == scheduled_time("2027-01-13T09:05:00Z")
    star = calendar_rule(cron="0 9 */2 JAN SUN,7", zone="UTC")
    assert star.preview(floor, 2) == ["2027-01-03T09:00:00Z", "2027-01-17T09:00:00Z"]


def test_cron_utc_catchup_preserves_exact_omissions_over_a_decade():
    rule = calendar_rule(cron="* * * * *", zone="UTC")
    first = scheduled_time("2020-01-01T00:00:00Z")
    through = scheduled_time("2030-01-01T12:31:47Z")
    steps = (through - first) // 60
    assert rule.coalesce(first, through) == (first + steps * 60, steps)
    assert rule.first(through) == first + (steps + 1) * 60


def test_calendar_expressions_skip_gaps_choose_first_fold_and_count_only_valid_times():
    cron = calendar_rule(cron="30 2 * * *", zone="Europe/Paris")
    spring = scheduled_time("2027-03-27T00:00:00Z")
    expected = ["2027-03-27T01:30:00Z", "2027-03-29T00:30:00Z", "2027-03-30T00:30:00Z"]
    assert cron.preview(spring) == expected
    rule = calendar_rule(rrule="DTSTART;TZID=Europe/Paris:20270327T023000\nRRULE:FREQ=DAILY;COUNT=3")
    assert rule.preview(spring, 5) == expected
    assert rule.coalesce(rule.first(spring), scheduled_time("2027-04-01T00:00:00Z")) == (
        scheduled_time(expected[-1]), 2,
    )
    fall = scheduled_time("2027-10-31T00:32:00Z")
    until = calendar_rule(rrule="DTSTART;TZID=Europe/Paris:20271029T023000\nRRULE:FREQ=DAILY;UNTIL=20271101T013000Z")
    assert until.preview(fall) == ["2027-11-01T01:30:00Z"]
    assert cron.preview(fall, 1) == ["2027-11-01T01:30:00Z"]


def test_rrule_seek_retains_dtstart_defaults_and_period_alignment():
    month_end = calendar_rule(rrule="DTSTART:20200131T085000Z\nRRULE:FREQ=MONTHLY;INTERVAL=2")
    floor = scheduled_time("2027-08-01T00:00:00Z")
    assert month_end.preview(floor) == ["2028-01-31T08:50:00Z", "2028-03-31T08:50:00Z", "2028-05-31T08:50:00Z"]
    last_workday = calendar_rule(rrule="DTSTART:20200131T085000Z\nRRULE:FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1")
    assert last_workday.preview(floor) == ["2027-08-31T08:50:00Z", "2027-09-30T08:50:00Z", "2027-10-29T08:50:00Z"]
    leap = calendar_rule(rrule="DTSTART:20200229T085000Z\nRRULE:FREQ=YEARLY")
    assert leap.preview(floor) == ["2028-02-29T08:50:00Z", "2032-02-29T08:50:00Z", "2036-02-29T08:50:00Z"]
    weekly = calendar_rule(rrule="DTSTART:20270106T090000Z\nRRULE:FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=MO,WE")
    assert weekly.preview(scheduled_time("2027-01-18T09:00:01Z")) == [
        "2027-01-20T09:00:00Z", "2027-02-01T09:00:00Z", "2027-02-03T09:00:00Z",
    ]


@pytest.mark.parametrize("options", [
    {"cron": "0 12 * * *"},
    {"cron": "0 12 * * * *", "zone": "UTC"},
    {"cron": "0 12 30 FEB *", "zone": "UTC"},
    {"cron": "*/0 * * * *", "zone": "UTC"},
    {"rrule": "DTSTART:20270327T023000\nRRULE:FREQ=DAILY"},
    {"rrule": "DTSTART;TZID=Europe/Paris:20270328T023000\nRRULE:FREQ=DAILY"},
    {"rrule": "DTSTART:20270327T023000Z\nRRULE:FREQ=SECONDLY"},
    {"rrule": "DTSTART:20270327T023000Z\nRRULE:FREQ=DAILY;BYSECOND=0,30"},
    {"rrule": "DTSTART:20270327T023000Z\nRRULE:FREQ=DAILY;COUNT=5;UNTIL=20280401T023000Z"},
    {"rrule": "DTSTART:20270327T023000Z\nRRULE:FREQ=MONTHLY;BYDAY=0MO"},
])
def test_invalid_calendar_expressions_are_refused(options):
    with pytest.raises(ValueError):
        calendar_rule(**options)


@pytest.mark.parametrize("registry", [("worktree", "handoff", "schedule"), ("workflow", "schedule")])
def test_calendar_preview_commands_share_the_same_parser(registry):
    import json

    from typer.testing import CliRunner

    from wairu.cli.main import app

    runner = CliRunner()
    prefix = [*registry, "preview", "--from", "2027-01-01T00:00:00Z"]
    cron = runner.invoke(app, [*prefix, "--cron", "5 9 * * MON", "--timezone", "UTC"])
    assert cron.exit_code == 0, cron.output
    assert json.loads(cron.stdout)[0] == "2027-01-04T09:05:00Z"
    rrule = runner.invoke(app, [*prefix, "--rrule", "DTSTART:20270101T090500Z\nRRULE:FREQ=DAILY;COUNT=1"])
    assert rrule.exit_code == 0, rrule.output
    assert json.loads(rrule.stdout) == ["2027-01-01T09:05:00Z"]
