"""Record model predictions for future monitoring."""
# PRIVACY NOTE:
# This prototype logs all model input features, including demographic
# information, to a local JSONL file. Production deployment must use
# data minimisation, pseudonymous customer identifiers, restricted
# access and a defined retention/deletion policy.
# See docs/monitoring-plan.md.

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "backend" / "predictions.jsonl"


def log_prediction(
    customer: dict,
    probability: float,
    threshold: float,
    churn: bool,
) -> None:
    """Append one prediction record to the JSONL log."""

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "inputs": customer,
        "probability": probability,
        "threshold": threshold,
        "churn": churn,
    }

    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    except Exception as exc:
        print(f"Prediction logging failed: {exc}")
