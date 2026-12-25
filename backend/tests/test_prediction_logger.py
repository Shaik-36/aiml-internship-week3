import json

from app import prediction_logger


def test_log_prediction_writes_record(tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"

    monkeypatch.setattr(
        prediction_logger,
        "LOG_PATH",
        log_file,
    )

    customer = {
        "gender": "Female",
        "tenure": 12,
        "Contract": "Month-to-month",
    }

    prediction_logger.log_prediction(
        customer=customer,
        probability=0.8064,
        threshold=0.5,
        churn=True,
    )

    assert log_file.exists()

    records = log_file.read_text(encoding="utf-8").splitlines()
    assert len(records) == 1

    record = json.loads(records[0])

    assert record["inputs"] == customer
    assert record["probability"] == 0.8064
    assert record["threshold"] == 0.5
    assert record["churn"] is True
    assert "timestamp" in record
