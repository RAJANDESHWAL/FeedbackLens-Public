"""Tune tree models and KMeans on the existing review benchmark splits."""

import argparse
import platform
import statistics
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from feedbacklens.review_features import review_details

from .review_model_data import (
    BINARY,
    DETAILS,
    Corpus,
    check_disjoint,
    classification,
    save_json,
    score,
    sentiment_probabilities,
    sentiment_target,
)
from .review_model_evaluate import key

SEED = 42
THREADS = 4
SVD_COMPONENTS = 96
DATASETS = {"datafiniti": ("sentiment", "rating"), "amazon_polarity": ("binary",)}
GRIDS = {
    "xgboost": (
        {"max_depth": 3, "n_estimators": 220, "learning_rate": 0.10},
        {"max_depth": 5, "n_estimators": 170, "learning_rate": 0.07},
        {"max_depth": 7, "n_estimators": 120, "learning_rate": 0.10},
    ),
    "random_forest": (
        {"max_depth": 16, "n_estimators": 160, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"max_depth": 28, "n_estimators": 200, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"max_depth": 22, "n_estimators": 160, "min_samples_leaf": 3, "max_features": 0.2},
    ),
}
CLUSTERS = (3, 6, 12, 24)


def fit_features(texts):
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=20_000,
        dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=12_000,
        dtype=np.float32,
    )
    word_matrix = word.fit_transform(texts)
    matrix = hstack((word_matrix, char.fit_transform(texts)), format="csr")
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, n_iter=5, random_state=SEED)
    return {"word": word, "char": char, "svd": svd}, svd.fit_transform(matrix)


def transform(bundle, texts):
    word_matrix = bundle["word"].transform(texts)
    matrix = hstack((word_matrix, bundle["char"].transform(texts)), format="csr")
    return bundle["svd"].transform(matrix)


def tree_matrix(latent, details):
    return np.column_stack((latent, details)).astype(np.float32, copy=False)


def train_trees(dataset, training, validation, train_latent, val_latent, out):
    from xgboost import XGBClassifier

    candidates, finalists = [], []
    x, vx = tree_matrix(train_latent, training.details), tree_matrix(val_latent, validation.details)
    for task in DATASETS[dataset]:
        labels = sentiment_target(training.target) if task == "sentiment" else training.target
        for family, settings in GRIDS.items():
            winner, best_model = None, None
            for params in settings:
                for weighting in ("natural", "balanced"):
                    common = {**params, "random_state": SEED, "n_jobs": THREADS}
                    if family == "xgboost":
                        model = XGBClassifier(
                            tree_method="hist",
                            max_bin=128,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            **common,
                        )
                    else:
                        model = RandomForestClassifier(**common)
                    weights = (
                        compute_sample_weight("balanced", labels)
                        if weighting == "balanced"
                        else None
                    )
                    start = time.perf_counter()
                    model.fit(x, labels, sample_weight=weights)
                    elapsed = time.perf_counter() - start
                    measured = score(task, validation.target, model.predict_proba(vx))
                    name = f"{dataset}-{task}-{family}"
                    record = {
                        "name": name,
                        "dataset": dataset,
                        "task": task,
                        "family": family,
                        "parameters": {**params, "weighting": weighting},
                        "validation": measured,
                        "fit_seconds": elapsed,
                    }
                    candidates.append(record)
                    if winner is None or key(record, task) > key(winner, task):
                        winner, best_model = record, model
                    print(name, params, weighting, key(record, task), flush=True)
            artifact = f"{winner['name']}.joblib"
            joblib.dump(best_model, out / artifact, compress=3)
            finalists.append(
                {**winner, "artifact": artifact, "model_bytes": (out / artifact).stat().st_size}
            )
    return candidates, finalists


def cluster_probs(cluster, labels, count):
    # Balance the training label totals so rare labels can distinguish clusters.
    totals = np.bincount(labels)
    votes = np.full((count, len(totals)), 1e-12)
    np.add.at(votes, (cluster, labels), 1 / totals[labels])
    return votes / votes.sum(axis=1, keepdims=True)


def silhouette(features, groups):
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(features), min(len(features), 1800), replace=False)
    labels = groups[indices]
    if not 1 < len(np.unique(labels)) < len(labels):
        return None
    return float(silhouette_score(features[indices], labels, metric="cosine"))


def train_clusters(dataset, training, validation, train_latent, val_latent, out):
    x, vx = normalize(train_latent), normalize(val_latent)
    task = "sentiment" if dataset == "datafiniti" else "binary"
    labels = sentiment_target(training.target) if task == "sentiment" else training.target
    candidates, topic_choice, sentiment_choice = [], None, None
    for count in CLUSTERS:
        started = time.perf_counter()
        model = KMeans(n_clusters=count, n_init=5, max_iter=180, random_state=SEED)
        train_groups = model.fit_predict(x)
        elapsed = time.perf_counter() - started
        groups = model.predict(vx)
        posterior = cluster_probs(train_groups, labels, count)
        measured = score(task, validation.target, posterior[groups])
        record = {
            "name": f"{dataset}-{task}-kmeans-k{count}",
            "dataset": dataset,
            "task": task,
            "family": "kmeans",
            "clusters": count,
            "fit_seconds": elapsed,
            "validation": measured,
            "validation_silhouette": silhouette(vx, groups),
            "validation_sizes": np.bincount(groups, minlength=count).tolist(),
        }
        candidates.append(record)
        artifact = f"{record['name']}.joblib"
        joblib.dump({"model": model, "class_probs": posterior}, out / artifact, compress=3)
        saved = {**record, "artifact": artifact, "model_bytes": (out / artifact).stat().st_size}
        if sentiment_choice is None or key(saved, task) > key(sentiment_choice, task):
            sentiment_choice = saved
        if saved["validation_silhouette"] is not None and (
            topic_choice is None
            or saved["validation_silhouette"] > topic_choice["validation_silhouette"]
        ):
            topic_choice = saved
        print(record["name"], key(record, task), record["validation_silhouette"], flush=True)
    if topic_choice is None:
        raise ValueError(f"No usable validation clustering for {dataset}.")
    return candidates, sentiment_choice, topic_choice


def time_predictions(predict, texts):
    predict(texts)
    durations = []
    for _ in range(3):
        started = time.perf_counter()
        predict(texts)
        durations.append(time.perf_counter() - started)
    return len(texts) / statistics.median(durations)


def evaluate(corpus, out, finalists, topics):
    yelp = corpus.load("uci_yelp", "test")
    splits = {
        dataset: [
            corpus.load(dataset, split, features=split == "test")
            for split in ("train", "validation", "test")
        ]
        for dataset in DATASETS
    }
    check_disjoint(yelp, *(split for collection in splits.values() for split in collection))
    results, topic_results = [], {}
    for dataset, (training, _, test) in splits.items():
        features = joblib.load(out / f"{dataset}-features.joblib")
        latent = transform(features, test.text)
        yelp_latent = transform(features, yelp.text)
        yelp_details = [
            [values[name] for name in DETAILS] for values in map(review_details, yelp.text)
        ]
        x, yx = tree_matrix(latent, test.details), tree_matrix(yelp_latent, yelp_details)
        for candidate in finalists:
            if candidate["dataset"] != dataset:
                continue
            task, family = candidate["task"], candidate["family"]
            model = joblib.load(out / candidate["artifact"])
            if family == "kmeans":
                pred = model["class_probs"][model["model"].predict(normalize(latent))]
                yelp_pred = model["class_probs"][model["model"].predict(normalize(yelp_latent))]
            else:
                pred = model.predict_proba(x)
                yelp_pred = model.predict_proba(yx)
            measured = score(task, test.target, pred)
            if task == "rating":
                yelp_pred = sentiment_probabilities(yelp_pred)
            external = (
                classification(
                    yelp.target,
                    yelp_pred.argmax(1),
                    BINARY,
                )
                if task == "binary"
                else classification(
                    yelp.target * 2,
                    yelp_pred.argmax(1),
                    BINARY,
                    indices=[0, 2],
                )
            )
            speed = time_predictions(
                partial(inference, features, model, family),
                test.text[:64],
            )
            result = {**candidate, "test": measured, "yelp": external, "cpu_rows_per_second": speed}
            print(
                candidate["name"],
                "test",
                {
                    k: v
                    for k, v in measured[task].items()
                    if k in ("accuracy", "macro_f1", "mae", "within_one")
                },
                flush=True,
            )
            results.append(result)
        topic_results[dataset] = evaluate_topics(
            out, features, topics[dataset], training, test, latent
        )
    save_json(out / "evaluation.json", {"finalists": results, "topics": topic_results})


def inference(features, model, family, texts):
    latent = transform(features, texts)
    if family == "kmeans":
        return model["class_probs"][model["model"].predict(normalize(latent))]
    details = [[values[name] for name in DETAILS] for values in map(review_details, texts)]
    return model.predict_proba(tree_matrix(latent, details))


def evaluate_topics(out, features, chosen, training, test, latent):
    model = joblib.load(out / chosen["artifact"])["model"]
    x = normalize(transform(features, training.text))
    groups = model.predict(x)
    test_x = normalize(latent)
    held_out = model.predict(test_x)
    word = features["word"]
    matrix, terms = word.transform(training.text), word.get_feature_names_out()
    background = np.asarray(matrix.mean(axis=0)).ravel()
    distances = model.transform(x)
    topics = []
    for number in range(chosen["clusters"]):
        indices = np.flatnonzero(groups == number)
        if not len(indices):
            continue
        mean = np.asarray(matrix[indices].mean(axis=0)).ravel()
        distinctiveness = mean / np.sqrt(background + 1e-8)
        terms_sorted = np.argsort(-distinctiveness)[:8]
        examples = indices[np.argsort(distances[indices, number], kind="stable")[:5]]
        topics.append(
            {
                "cluster": number,
                "keywords": terms[terms_sorted].tolist(),
                "train_rows": len(indices),
                "test_rows": int(np.count_nonzero(held_out == number)),
                "example_source_rows": [training.source_rows[i] for i in examples],
            }
        )
    labels = sentiment_target(test.target) if chosen["task"] == "sentiment" else test.target
    return {
        **chosen,
        "test_silhouette": silhouette(test_x, held_out),
        "sentiment_alignment_ari": adjusted_rand_score(labels, held_out),
        "sentiment_alignment_nmi": normalized_mutual_info_score(labels, held_out),
        "topics": topics,
    }


def run(data, out):
    corpus = Corpus(data)
    out.mkdir(parents=True)
    save_json(
        out / "protocol.json",
        {
            "seed": SEED,
            "threads": THREADS,
            "cpu": platform.processor(),
            "versions": {name: version(name) for name in ("numpy", "scikit-learn", "xgboost")},
            "dataset_manifest_sha256": corpus.digest,
            "svd_components": SVD_COMPONENTS,
            "tree_grid": GRIDS,
            "weighting": ["natural", "balanced"],
            "kmeans_k": CLUSTERS,
            "choices": "Sentiment macro F1, rating MAE, and topic cosine silhouette on validation.",
            "test_history": "The existing Part 2 benchmark has previously used these test splits.",
        },
    )
    finalists, topics = [], {}
    for dataset in DATASETS:
        training = corpus.load(dataset, "train", features=True)
        validation = corpus.load(dataset, "validation", features=True)
        check_disjoint(training, validation)
        print(f"Fitting {dataset} features on {len(training.text):,} training reviews", flush=True)
        start = time.perf_counter()
        features, latent = fit_features(training.text)
        validation_latent = transform(features, validation.text)
        print(f"Features ready in {time.perf_counter() - start:.1f}s", flush=True)
        joblib.dump(features, out / f"{dataset}-features.joblib", compress=3)
        tree_trials, winners = train_trees(
            dataset, training, validation, latent, validation_latent, out
        )
        finalists.extend(winners)
        cluster_trials, cluster, topics[dataset] = train_clusters(
            dataset,
            training,
            validation,
            latent,
            validation_latent,
            out,
        )
        finalists.append(cluster)
        save_json(
            out / f"{dataset}-validation.json",
            {"candidates": cluster_trials + tree_trials},
        )
    save_json(out / "selection.json", {"finalists": finalists, "topics": topics})
    evaluate(corpus, out, finalists, topics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/research/review-analytics-v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=THREADS):
        run(args.data, args.out)
