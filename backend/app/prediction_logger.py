"""Record model predictions for future monitoring."""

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

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")