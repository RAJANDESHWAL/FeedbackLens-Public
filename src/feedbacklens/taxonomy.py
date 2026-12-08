"""FeedbackLens complaint taxonomy and annotation state."""

from enum import StrEnum


class ComplaintLabel(StrEnum):
    DELIVERY = "delivery"
    PRODUCT_QUALITY = "product_quality"
    NOT_AS_DESCRIBED = "not_as_described"
    PACKAGING_DAMAGE = "packaging_damage"
    PRICING_VALUE = "pricing_value"
    REFUND_RETURN = "refund_return"
    CUSTOMER_SUPPORT = "customer_support"
    PAYMENT_BILLING = "payment_billing"
    USABILITY_SETUP = "usability_setup"
    NONE = "none"


COMPLAINT_LABELS = tuple(label.value for label in ComplaintLabel if label != ComplaintLabel.NONE)
SENTIMENT_LABELS = ("positive", "neutral", "negative")


class ComplaintStatus(StrEnum):
    CLASSIFIED = "classified"
    NONE = "none"
    OUT_OF_TAXONOMY = "out_of_taxonomy"
    UNCERTAIN = "uncertain"
    UNUSABLE = "unusable"


def validate_annotation(status: ComplaintStatus, labels: list[str]) -> tuple[str, ...]:
    if status == ComplaintStatus.CLASSIFIED and labels and "none" not in labels:
        return validate_labels(labels)
    if status == ComplaintStatus.NONE and labels == ["none"]:
        return ("none",)
    if (
        status
        in {
            ComplaintStatus.OUT_OF_TAXONOMY,
            ComplaintStatus.UNCERTAIN,
            ComplaintStatus.UNUSABLE,
        }
        and not labels
    ):
        return ()
    raise ValueError("Complaint status and selected labels do not agree.")


def validate_labels(labels: list[str]) -> tuple[str, ...]:
    """Validate an explicit annotation, without inferring absent or uncertain labels."""
    if not labels:
        raise ValueError("An explicit annotation needs at least one taxonomy label.")
    if set(labels) - {*COMPLAINT_LABELS, ComplaintLabel.NONE.value}:
        raise ValueError("Unknown taxonomy label.")
    if "none" in labels and len(set(labels)) > 1:
        raise ValueError("none cannot coexist with a complaint label.")
    return tuple(dict.fromkeys(labels))
