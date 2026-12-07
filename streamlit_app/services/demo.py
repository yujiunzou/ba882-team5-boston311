from collections import Counter
from datetime import datetime, timedelta, timezone

from services.data import GROUPS
from services.prediction import Prediction
from services.settings import ServiceError

# Fictional records and scores for exercising the workflows without cloud access.
FIXTURES = {
    "demo:1001": ("Public Works", "Dorchester", "Pothole", 0.86, 7),
    "demo:1002": ("Public Works", "East Boston", "Missed pickup", 0.72, 4),
    "demo:1003": ("Transportation", "Roxbury", "Damaged sign", 0.53, 16),
    "demo:1004": ("Public Works", "Dorchester", "Streetlight", 0.34, 24),
    "demo:1005": ("Transportation", "East Boston", "Damaged sign", None, -3),
    "demo:1006": ("Public Works", "Roxbury", "Pothole", 0.45, 36),
}


class DemoData:
    def candidates(self, limit, department):
        now = datetime.now(timezone.utc)
        ordered = sorted(FIXTURES.items(), key=lambda item: item[1][4])
        return [
            dict(service_request_key=key, department_name=dept, neighborhood_geo=area,
                 service_type_std=service, target_close_at=now + timedelta(hours=hours),
                 source_loaded_at=now)
            for key, (dept, area, service, _, hours) in ordered
            if hours > 0 and (not department or dept == department)
        ][:limit]

    def aggregate(self, group, metric, department=""):
        index = list(GROUPS).index(group)
        opened, overdue = Counter(), Counter()
        for dept, area, service, _, hours in FIXTURES.values():
            if department and dept != department:
                continue
            name = (dept, area, service)[index]
            opened[name] += 1
            if hours < 0:
                overdue[name] += 1
        primary = opened if metric == "open" else overdue
        now = datetime.now(timezone.utc)
        return [
            dict(group_name=name, open_requests=opened[name], overdue_open_requests=overdue[name],
                 source_loaded_at=now, excluded_for_freshness=0, unassigned_open_requests=0)
            for name in sorted(opened, key=lambda name: (-primary[name], name))
        ]


class DemoPredictor:
    def token(self):
        return None

    def predict(self, key, token=None):
        if key not in FIXTURES:
            raise ServiceError("Demo request was not found. Try demo:1001.")
        _, _, _, score, _ = FIXTURES[key]
        if score is None:
            raise ServiceError("This demo request is already overdue and ineligible.")
        now = datetime.now(timezone.utc)
        return Prediction(key, "synthetic-fixture", "demo", "demo", None, score, "Demo score",
                          now, now, "demo")
