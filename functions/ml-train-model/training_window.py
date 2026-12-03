"""Training window configuration for Boston 311 ML."""

from datetime import date, datetime, timezone
from copy import deepcopy


SUPPORTED_TRAINING_STRATEGIES = {
    "fixed",
    "monthly_expanding",
}

RECENT_TRAINING_START = "2026-07-01"

WINDOW_FIELDS = (
    "training_cutoff",
    "recent_training_end",
    "validation_start",
    "validation_end",
    "validation_label_cutoff",
)


def parse_date(value, field):

    if not isinstance(value, str):
        raise ValueError(f"{field} must be YYYY-MM-DD")

    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid date for {field}: {value}"
        ) from exc

    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be YYYY-MM-DD")

    return parsed


def validate_training_window(config, as_of_date=None):

    strategy = config.get(
        "training_strategy", "fixed"
    )

    if strategy not in SUPPORTED_TRAINING_STRATEGIES:
        raise ValueError("Unsupported training_strategy")

    config["training_strategy"] = strategy

    if strategy == "fixed":

        if any(field in config for field in WINDOW_FIELDS):
            raise ValueError(
                "Dynamic dates require monthly_expanding"
            )

        return config

    if config.get("feature_set") != "v1":
        raise ValueError(
            "Monthly expanding currently supports v1 only"
        )

    dates = {
        field: parse_date(config.get(field), field)
        for field in WINDOW_FIELDS
    }

    recent_start = date.fromisoformat(
        RECENT_TRAINING_START
    )

    if not (
        recent_start
        <= dates["recent_training_end"]
        <= dates["training_cutoff"]
        <= dates["validation_start"]
        < dates["validation_end"]
        <= dates["validation_label_cutoff"]
    ):
        raise ValueError(
            "Invalid temporal training window"
        )

    if as_of_date is None:
        as_of_date = datetime.now(timezone.utc).date()

    if dates["validation_label_cutoff"] > as_of_date:
        raise ValueError(
            "Validation label cutoff cannot be in the future"
        )

    if dates["training_cutoff"].day != 1:
        raise ValueError(
            "Monthly training cutoff must be first day of month"
        )

    return config


def get_split_definition(config, fixed_definition):

    config = validate_training_window(dict(config))

    definition = deepcopy(fixed_definition)

    if config["training_strategy"] == "fixed":
        return definition

    definition["training_strategy"] = "monthly_expanding"

    definition["train"] = {
        "historical": deepcopy(
            fixed_definition["train"]
        ),
        "recent": {
            "source_system": "new",
            "opened_date_from": RECENT_TRAINING_START,
            "opened_date_before": config["recent_training_end"],
            "closed_at_before": (
                config["training_cutoff"] + "T00:00:00"
            ),
        },
        "combination": "historical_or_recent",
    }

    definition["validation"] = {
        "source_system": "new",
        "opened_date_from": config["validation_start"],
        "opened_date_before": config["validation_end"],
        "closed_at_before": (
            config["validation_label_cutoff"] + "T00:00:00"
        ),
    }

    return definition
