import json
import math

import pytest

from feedbacklens.annotations import LABELS
from feedbacklens.complaints import load_complaint_model
from feedbacklens.errors import FeedbackLensError
from feedbacklens.review_features import review_details


def test_review_columns_preserve_negation_amount_duration_and_mixed_signals():
    text = "Great sound BUT the battery failed after 2 hours! Paid $19.99. It won't charge."
    details = review_details(text)
    assert details["mixed_signals"] == 1
    assert details["money_amount"] == details["duration"] == details["contrast"] == 1
    assert details["quality_with_failure"] == details["quality_with_negation"] == 1
    assert details["negation_count"] > 0
    assert details["uppercase_share"] > 0
    assert details["returns_mentions"] == 0
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in details.values())
    assert all(0 <= value <= 1 for value in review_details(text * 500).values())
    assert set(review_details("")) == set(details)
    assert not any("mentions" in name for name in review_details(text, domains=False))


def test_numerical_feature_export_matches_training_and_never_infers_from_length_alone(tmp_path):
    np = pytest.importorskip("numpy")
    from notebooks.complaint_feature_experiment import fit

    texts = [
        "battery failed after two hours",
        "battery failed after three hours",
        "return refused by seller",
        "refund refused by seller",
        "excellent product works great",
        "great product works perfectly",
    ]
    y = np.zeros((6, len(LABELS)), dtype=int)
    y[:2, 1] = 1
    y[2:4, 5] = 1
    y[4:, 9] = 1
    predict, artifact = fit(texts, y, "review-details-v1", 3)
    artifact["thresholds"] = [0.5] * len(LABELS)
    path = tmp_path / "features.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    restored = load_complaint_model(path)
    probes = ["refund refused", "great product but battery failed after 2 hours"]
    assert np.allclose(predict(probes), [list(restored.predict(t).scores.values()) for t in probes])
    assert restored.predict("zxqv qzxv").status == "uncertain"
    artifact["features"][-1]["vocabulary"]["source_name"] = 0
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(FeedbackLensError, match="Invalid"):
        load_complaint_model(path)
