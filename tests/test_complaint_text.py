import json

import pytest

from feedbacklens.annotations import LABELS
from feedbacklens.complaint_text import prepare_complaint_text, text_profile
from feedbacklens.complaints import load_complaint_model
from feedbacklens.errors import FeedbackLensError


def test_cleaning_preserves_complaint_evidence_and_masks_contact_details():
    value = prepare_complaint_text(
        "<p>Can't get a refund<br>pending &amp; charged $19.99 twice.</p>"
        "Battery < 2 hours. Email a@example.com or +1 (212) 555-0199. "
        "Details https://example.com/order."
    )
    assert "refund pending" in value
    assert "Can't" in value and "$19.99 twice" in value and "Battery < 2 hours." in value
    assert "[EMAIL]" in value and "[PHONE]" in value and "[URL]" in value
    assert "example.com" not in value
    assert "<p>" not in value
    with pytest.raises(ValueError, match="nonempty"):
        prepare_complaint_text(None)
    with pytest.raises(ValueError, match="empty after"):
        prepare_complaint_text("<p></p>")
    assert len(prepare_complaint_text("long review " * 1000)) > 10_000


def test_profile_measures_before_case_and_url_normalization():
    result = text_profile("USB failed. Paid $20! https://example.com")
    assert result["num_abbreviations"] == 1
    assert result["num_digits"] == 2
    assert result["contains_url"] == 1
    assert result["message_length"] == 41


def test_exported_cleaning_model_matches_training_and_rejects_unknown_analyzer(tmp_path):
    np = pytest.importorskip("numpy")
    from notebooks.complaint_experiment import fit_linear

    samples = [
        "<b>Battery</b> dies quickly at https://shop.example/a",
        "Battery dies quickly at https://shop.example/b",
        "Refund pending. Charged $19.99 twice.",
        "Refund pending, charged $19.99 twice!",
        "Great product. Love it.",
        "Great product, love it!",
    ]
    targets = np.zeros((6, len(LABELS)), dtype=int)
    targets[:2, 1] = 1
    targets[2:4, 5] = 1
    targets[4:, 9] = 1
    active = tuple(bool(targets[:, i].any()) for i in range(len(LABELS)))
    candidate = fit_linear(
        samples, targets, ("clean-word-v1", "clean-char-v1"), True, active, max_df=0.95
    )
    artifact = {**candidate.artifact, "thresholds": [0.5] * len(LABELS)}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    restored = load_complaint_model(path)
    probes = ["<p>Battery<br>dies</p> quickly.", "Refund pending at www.shop.example!"]
    assert np.allclose(
        candidate.predict_scores(probes),
        [list(restored.predict(t).scores.values()) for t in probes],
    )
    artifact["features"][0]["kind"] = "unknown-cleaner-v999"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(FeedbackLensError, match="Invalid"):
        load_complaint_model(path)
