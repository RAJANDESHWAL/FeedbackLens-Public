# ruff: noqa: E402
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import joblib  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from notebooks.review_model_data import (
    classification,
    score,
    sentiment_probabilities,
    sentiment_target,
    star_predictions,
)
from notebooks.review_model_linear import probabilities, transform


def test_ordered_star_decision_and_sentiment_probability_aggregation():
    probabilities = np.array([[0.3, 0.25, 0.1, 0.15, 0.2], [0.05, 0.05, 0.4, 0.25, 0.25]])
    assert star_predictions(probabilities).tolist() == [1, 2]
    assert sentiment_probabilities(probabilities).argmax(1).tolist() == [0, 2]
    assert sentiment_target(np.arange(5)).tolist() == [0, 0, 1, 2, 2]
    measured = score("rating", np.array([0, 4]), probabilities)["rating"]
    assert measured["mae"] == 1.5 and measured["within_one"] == 0.5
    external = classification(
        np.array([0, 2]), np.array([1, 2]), ("negative", "positive"), indices=[0, 2]
    )
    assert external["accuracy"] == 0.5 and external["macro_f1"] == 0.5


def test_saved_linear_features_match_training_and_use_training_vocabulary(tmp_path):
    texts = ["battery failed", "battery broke", "great sound", "great quality"]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2)).fit(texts)
    bundle = {"vectorizers": [vectorizer], "details": True, "task": "sentiment"}
    matrix = transform(bundle, texts)
    assert matrix.shape[1] == len(vectorizer.vocabulary_) + 44
    model = LogisticRegression().fit(matrix, [0, 0, 1, 1])
    bundle["model"] = model
    path = tmp_path / "trusted-model.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    assert np.allclose(probabilities(loaded, texts), model.predict_proba(matrix))
    before = dict(vectorizer.vocabulary_)
    probabilities(loaded, ["unseentoken battery"])
    assert vectorizer.vocabulary_ == before and "unseentoken" not in before
    from feedbacklens.complaint_text import prepare_complaint_text

    with pytest.raises(ValueError):
        prepare_complaint_text(" ")
