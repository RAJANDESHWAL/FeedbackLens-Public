"""Local corpus clustering and evidence summaries."""

import importlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from pathlib import Path
from typing import Any

from feedbacklens.errors import FeedbackLensError


class TopicMethod(StrEnum):
    KMEANS = "kmeans"
    BERTOPIC = "bertopic"


@dataclass(frozen=True)
class Topic:
    number: int
    keywords: tuple[str, ...]
    representative_rows: tuple[int, ...]
    coherence: float | None

    @property
    def suggested_name(self) -> str:
        return " / ".join(self.keywords[:3]) or f"Topic {self.number}"


@dataclass(frozen=True)
class TopicResult:
    topics: tuple[Topic, ...]
    assignments: dict[int, tuple[int | None, float | None]]
    distinct_texts: int
    seconds: float
    note: str | None = None


def _module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise FeedbackLensError("Install the 'topics' extra to run topic analysis.") from error


def _coherence(
    keywords: Sequence[str], documents_by_term: dict[str, set[int]], size: int
) -> float | None:
    scores = []
    for a, b in combinations(keywords[:6], 2):
        left, right = documents_by_term.get(a, set()), documents_by_term.get(b, set())
        if not left or not right:
            continue
        both = len(left & right) / size
        if not both:
            scores.append(-1.0)
        elif both < 1:
            scores.append(math.log(both / (len(left) * len(right) / size**2)) / -math.log(both))
        else:
            scores.append(0.0)
    return sum(scores) / len(scores) if scores else None


def discover(
    rows: Sequence[tuple[int, str]],
    method: TopicMethod,
    *,
    clusters: int = 8,
    min_cluster_size: int = 5,
    checkpoint: Path | None = None,
    seed: int = 42,
) -> TopicResult:
    if method == TopicMethod.KMEANS and clusters < 2:
        raise FeedbackLensError("KMeans needs at least two requested clusters.")
    if method == TopicMethod.BERTOPIC and min_cluster_size < 3:
        raise FeedbackLensError("BERTopic minimum cluster size must be at least three.")
    started = time.perf_counter()
    vectorizer_type = _module("sklearn.feature_extraction.text").TfidfVectorizer
    analyzer = vectorizer_type(stop_words="english", ngram_range=(1, 2)).build_analyzer()
    grouped: dict[str, list[int]] = {}
    texts_by_key: dict[str, str] = {}
    assignments: dict[int, tuple[int | None, float | None]] = {}
    for row_id, text in rows:
        if row_id in assignments:
            raise FeedbackLensError("Topic input row IDs must be unique.")
        assignments[row_id] = (None, None)
        if analyzer(text):
            key = text.casefold()
            grouped.setdefault(key, []).append(row_id)
            texts_by_key.setdefault(key, text)
    texts = list(texts_by_key.values())
    size = len(texts)

    def finish(topics: Sequence[Topic], note: str | None = None) -> TopicResult:
        return TopicResult(tuple(topics), assignments, size, time.perf_counter() - started, note)

    minimum = max(8, min_cluster_size * 2) if method == TopicMethod.BERTOPIC else 3
    if size < minimum:
        return finish([], f"Need at least {minimum} distinct texts with usable terms.")
    scores: Sequence[float]
    if method == TopicMethod.KMEANS:
        np = _module("numpy")
        vectorizer = vectorizer_type(stop_words="english", ngram_range=(1, 2), max_features=20_000)
        matrix = vectorizer.fit_transform(texts)
        distinct_vectors = len(
            {tuple(sorted(zip(row.indices, row.data, strict=True))) for row in matrix}
        )
        if distinct_vectors < 2:
            return finish([], "Need at least two distinct TF-IDF vectors.")
        estimator = _module("sklearn.cluster").KMeans(
            n_clusters=min(clusters, size - 1, distinct_vectors), n_init=10, random_state=seed
        )
        with _module("threadpoolctl").threadpool_limits(limits=4):
            labels = estimator.fit_predict(matrix)
        centers = estimator.cluster_centers_
        norms = np.linalg.norm(centers, axis=1)
        words = vectorizer.get_feature_names_out()
        scores = [
            float((matrix[i] @ centers[label]).item() / max(float(norms[label]), 1e-12))
            for i, label in enumerate(labels)
        ]
        keywords = {
            int(label): tuple(
                str(words[index])
                for index in centers[label].argsort()[::-1][:10]
                if centers[label][index] > 0
            )
            for label in set(labels)
        }
    else:
        labels, scores, keywords = _bertopic(texts, checkpoint, min_cluster_size, seed)
    documents_by_term: dict[str, set[int]] = {}
    tracked = {word for terms in keywords.values() for word in terms[:6]}
    members: dict[int, list[tuple[int, float]]] = {}
    for index, ((_, source_rows), text, label, score) in enumerate(
        zip(grouped.items(), texts, labels, scores, strict=True)
    ):
        for term in tracked.intersection(analyzer(text)):
            documents_by_term.setdefault(term, set()).add(index)
        number = int(label)
        if number == -1:
            continue
        score = max(0.0, min(1.0, float(score)))
        for row_id in source_rows:
            assignments[row_id] = (number, score)
        members.setdefault(number, []).append((source_rows[0], score))
    topics = [
        Topic(
            number,
            keywords[number],
            tuple(row for row, _ in sorted(members[number], key=lambda x: (-x[1], x[0]))[:5]),
            _coherence(keywords[number], documents_by_term, size),
        )
        for number in sorted(members)
    ]
    return finish(topics, None if topics else "No stable topic groups were found.")


def _bertopic(
    texts: list[str], checkpoint: Path | None, min_size: int, seed: int
) -> tuple[Sequence[int], Sequence[float], dict[int, tuple[str, ...]]]:
    if checkpoint is None or not (checkpoint / "model.safetensors").is_file():
        raise FeedbackLensError("Prepare the local MiniLM checkpoint with prepare_topic_model.py.")
    torch = _module("torch")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    encoder = _module("sentence_transformers").SentenceTransformer(
        str(checkpoint.resolve()), device="cpu", local_files_only=True, trust_remote_code=False
    )
    embeddings = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    model = _module("bertopic").BERTopic(
        embedding_model=None,
        umap_model=_module("umap").UMAP(
            n_neighbors=min(15, len(texts) - 1),
            n_components=min(5, len(texts) - 2),
            metric="cosine",
            random_state=seed,
            n_jobs=1,
        ),
        hdbscan_model=_module("hdbscan").HDBSCAN(
            min_cluster_size=min_size,
            min_samples=min(5, min_size),
            core_dist_n_jobs=1,
            prediction_data=True,
        ),
        vectorizer_model=_module("sklearn.feature_extraction.text").CountVectorizer(
            stop_words="english", ngram_range=(1, 2)
        ),
    )
    labels, probabilities = model.fit_transform(texts, embeddings=embeddings)
    keywords = {
        int(topic): tuple(term for term, weight in model.get_topic(topic) if term and weight > 0)
        for topic in set(labels)
        if topic != -1
    }
    return labels, probabilities if probabilities is not None else [0.0] * len(texts), keywords
