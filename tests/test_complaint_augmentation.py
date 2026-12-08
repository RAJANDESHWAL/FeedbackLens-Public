import pytest

from feedbacklens.annotations import Annotation
from feedbacklens.taxonomy import ComplaintStatus


def test_supplement_cannot_bridge_training_and_held_out_reviews():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    from notebooks.complaint_augmentation import assign_supplement

    def row(identifier, text, *products):
        return Annotation(
            identifier,
            text,
            ComplaintStatus.CLASSIFIED,
            ("delivery",),
            "synthetic",
            "fixture",
            products,
        )

    original = {
        "train": [row("train", "The courier went to the wrong street.", "sku-1")],
        "validation": [row("validation", "My package remains in transit.", "sku-2")],
        "test": [row("test", "The delivery missed the agreed deadline.", "sku-3")],
    }
    supplement = [
        row("exact-copy", "My package remains in transit."),
        row("shared-train-product", "The parcel was never dispatched.", "sku-1"),
        row("shared-test-product", "The seller gave me an invalid tracking number.", "sku-3"),
        row("bridge", "My delivery went to my previous address.", "new-sku", "sku-2"),
        row("connected", "The carrier says delivery is suspended.", "new-sku"),
        row("new-1", "My parcel sat at the depot.", "distinct"),
        row("new-2", "The shipment arrived a week later.", "distinct"),
    ]
    train, challenge, excluded = assign_supplement(original, supplement, 42)
    assert {item.row_id for item in train} == {"shared-train-product"}
    assert {item.row_id for item in challenge} == {"new-1", "new-2"}
    assert set(excluded) == {"exact-copy", "shared-test-product", "bridge", "connected"}
