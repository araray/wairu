"""Advisory activity notices shared by local and attached AVUI clients."""

from avui.widget import WidgetConfig
from avui.widgets import NotificationCenter, NotificationRequest, NotificationSeverity

from wairu.host.job_access import job_state, review_notice


class ActivityNotices(NotificationCenter):
    def __init__(self):
        super().__init__(WidgetConfig("activity-notices"))
        self.set_max_visible(2)

    def announce(self, message, severity=NotificationSeverity.INFO):
        result = self.post(NotificationRequest(message, severity))
        return result.id if result.accepted else None

    def waiting(self, message):
        return self.announce(message, NotificationSeverity.WARNING)

    def resolved(self, notice_id):
        if notice_id is not None:
            self.acknowledge(notice_id, "request closed")

    async def job_completed(self, row):
        if row is None:
            return self.announce("Job completion history changed · /jobs", NotificationSeverity.WARNING) is not None
        severity = NotificationSeverity.SUCCESS if row["returncode"] == 0 else NotificationSeverity.WARNING
        if row["returncode"] == 0 and (batch := row.get("swarm_batch")):
            return self.announce(f"Swarm review job finished · /swarm status {batch}", severity) is not None
        # Job labels can contain command arguments. Keep them in the explicit /jobs view.
        message = f"Job {job_state(row)} · /jobs read {row['id']}"
        return self.announce(message, severity) is not None

    async def review_completed(self, row):
        severity = NotificationSeverity.SUCCESS if row and row["state"] == "completed" else NotificationSeverity.WARNING
        return self.announce(review_notice(row), severity) is not None
