"""Monthly training configuration for Boston 311 Airflow."""

from datetime import date, timedelta


RECENT_TRAINING_START = date(2026, 7, 1)

WINDOW_FIELDS = (
    "training_cutoff",
    "recent_training_end",
    "validation_start",
    "validation_end",
    "validation_label_cutoff",
)


MODEL_CONFIGURATIONS = [
    {
        "experiment_id": "airflow_logistic_regression",
        "model_type": "logistic_regression",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 1.0,
        "classification_threshold": 0.40,
    },
    {
        "experiment_id": "airflow_random_forest",
        "model_type": "random_forest",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 1.0,
        "classification_threshold": 0.25,
    },
    {
        "experiment_id": "airflow_gradient_boosting",
        "model_type": "gradient_boosting",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 3.0,
        "classification_threshold": 0.45,
        "hyperparameters": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_leaf": 1,
            "subsample": 1.0,
        },
    },
    {
        "experiment_id": "airflow_catboost",
        "model_type": "catboost",
        "feature_set": "v1",
        "training_scope": "combined",
        "positive_class_weight": 3.0,
        "classification_threshold": 0.45,
        "hyperparameters": {
            "iterations": 300,
            "depth": 6,
            "learning_rate": 0.05,
        },
    },
]


def parse_date(value, field):
    if not isinstance(value, str):
        raise ValueError(f"{field} must be YYYY-MM-DD")

    parsed = date.fromisoformat(value)

    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be YYYY-MM-DD")

    return parsed


def previous_month(value):
    return (
        value.replace(day=1) - timedelta(days=1)
    ).replace(day=1)


def validate_window(config, as_of_date):
    strategy = config.get("training_strategy", "fixed")

    if strategy == "fixed":
        if any(field in config for field in WINDOW_FIELDS):
            raise ValueError("Fixed strategy cannot contain monthly dates")

        return {"training_strategy": "fixed"}

    if strategy != "monthly_expanding":
        raise ValueError("Unsupported training strategy")

    dates = {
        field: parse_date(config.get(field), field)
        for field in WINDOW_FIELDS
    }

    if not (
        RECENT_TRAINING_START
        <= dates["recent_training_end"]
        <= dates["training_cutoff"]
        <= dates["validation_start"]
        < dates["validation_end"]
        <= dates["validation_label_cutoff"]
        <= as_of_date
    ):
        raise ValueError("Invalid or future training window")

    if dates["training_cutoff"].day != 1:
        raise ValueError("Training cutoff must be first day of month")

    return {
        "training_strategy": strategy,
        **{
            field: dates[field].isoformat()
            for field in WINDOW_FIELDS
        },
    }


def resolve_training_window(as_of_date, conf=None):
    """Resolve an explicit historical window or previous-month window."""

    conf = dict(conf or {})

    strategy = conf.get(
        "training_strategy",
        "monthly_expanding",
    )

    if strategy == "fixed":
        return validate_window(conf, as_of_date)

    if strategy != "monthly_expanding":
        raise ValueError("Unsupported training strategy")

    explicit_fields = [
        field for field in WINDOW_FIELDS
        if field in conf
    ]

    if explicit_fields:
        if len(explicit_fields) != len(WINDOW_FIELDS):
            raise ValueError("Provide all five explicit window dates")

        return validate_window(conf, as_of_date)

    cutoff = previous_month(as_of_date)
    label_cutoff = as_of_date.replace(day=1)

    config = {
        "training_strategy": "monthly_expanding",
        "training_cutoff": cutoff.isoformat(),
        "recent_training_end": cutoff.isoformat(),
        "validation_start": cutoff.isoformat(),
        "validation_end": (
            cutoff + timedelta(days=15)
        ).isoformat(),
        "validation_label_cutoff": label_cutoff.isoformat(),
    }

    return validate_window(config, as_of_date)


def expected_split_definition(config):
    """Construct the expected Training Function split contract."""

    definition = {
        "eligibility": {
            "is_training_eligible": True,
            "is_closed": True,
        },
        "train": {
            "opened_date_before": "2026-06-01",
            "closed_at_before": "2026-07-01T00:00:00",
            "maturity_reference_date": "2026-07-01",
            "legacy_maturity_days": 60,
            "new_maturity_days": 30,
        },
        "validation": {
            "source_system": "new",
            "opened_date_from": "2026-07-01",
            "opened_date_before": "2026-09-01",
            "closed_at_before": "2026-10-01T00:00:00",
        },
        "training_scope": {
            "combined": ["legacy", "new"],
            "new_only": ["new"],
        },
    }

    if config.get("training_strategy", "fixed") == "fixed":
        return definition

    definition["training_strategy"] = "monthly_expanding"

    definition["train"] = {
        "historical": definition["train"],
        "recent": {
            "source_system": "new",
            "opened_date_from": "2026-07-01",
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


def validate_response_window(result, config):
    expected_strategy = config.get("training_strategy", "fixed")

    if result.get("training_strategy") != expected_strategy:
        raise ValueError("Training strategy mismatch")

    if result.get("split_definition") != expected_split_definition(config):
        raise ValueError("Training split definition mismatch")

    return True
