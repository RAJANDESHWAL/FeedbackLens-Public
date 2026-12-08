"""Invented examples for pipeline checks. These are not human annotations."""

from feedbacklens.annotations import LABELS, Annotation
from feedbacklens.taxonomy import ComplaintStatus

EXAMPLES = (
    (
        "parcel arrived a week late",
        "courier kept missing my place",
        "lost package in transit",
        "driver delivered to a wrong address",
        "the shipment never reached me",
        "no tracking updates after dispatch",
        "delivery took three more days",
        "the carrier sent it back without calling",
    ),
    (
        "battery dies before lunch",
        "it stopped working in a week",
        "defective switch out of the box",
        "the hinge snapped on day one",
        "screen shows dead pixels",
        "motor burned out quickly",
        "one speaker rattles at any volume",
        "the power connection snapped",
    ),
    (
        "listing promised wool but sent nylon",
        "wrong color came in the box",
        "received the wrong item entirely",
        "product is not as described",
        "advertised size differs from the label",
        "received a counterfeit model",
        "the pictured attachments are not included",
        "the wrong size came in the correct wrapper",
    ),
    (
        "crushed box left scratches on the glass",
        "no padding kept the parts apart",
        "outer parcel was ripped open",
        "damaged packaging let rain inside",
        "the cardboard collapsed under its weight",
        "item broke because it was packed loose",
        "the shipping box arrived crushed",
        "a puncture through the carton damaged the lid",
    ),
    (
        "not worth the money",
        "too expensive for the function",
        "overpriced for a small stand",
        "a hidden fee appeared at checkout",
        "better value from the cheaper brand",
        "too little capacity for that price",
        "unexpected service fee made the price jump",
        "the final cost was far higher than advertised",
    ),
    (
        "my refund is still pending",
        "the shop refused my return",
        "the replacement never shipped",
        "refund missing after two weeks",
        "the return request keeps getting denied",
        "no exchange allowed despite the warranty",
        "the refund arrived in the wrong amount",
        "they keep canceling the replacement order",
    ),
    (
        "a rude agent ended the chat",
        "support never replied",
        "the helpdesk was unhelpful",
        "the support staff hung up",
        "had to repeat my question to five agents",
        "customer service kept sending canned replies",
        "support ignored my email",
        "the service rep mocked my question",
    ),
    (
        "my card was charged twice",
        "billing error on the invoice",
        "payment failed at checkout",
        "two debits for a single order",
        "the receipt has the wrong tax amount",
        "checkout took payment and showed an error",
        "double charge appeared on the card",
        "the invoice shows a recurring charge I never signed up for",
    ),
    (
        "the app crashes when pairing",
        "confusing instructions skipped the first step",
        "it was hard to install",
        "the setup guide omitted the reset step",
        "navigation to the settings was confusing",
        "it was difficult to set up",
        "the installer switches to a blank page",
        "there is no clue how to start calibration",
    ),
    (
        "works great for my needs",
        "the keyboard feels good",
        "delivered on the date given",
        "excellent product",
        "the package contains a blue cable",
        "I like the clean design",
        "it connects right away",
        "works as expected",
    ),
)


def examples():
    rows = []
    for label, phrases in zip(LABELS, EXAMPLES, strict=True):
        status = ComplaintStatus.NONE if label == "none" else ComplaintStatus.CLASSIFIED
        for phrase in phrases:
            identifier = f"synthetic-{len(rows) + 1}"
            rows.append(
                Annotation(identifier, phrase, status, (label,), "synthetic", "fixture", ())
            )
    rows.extend(
        [
            Annotation(
                "synthetic-multi",
                "Arrived late and I was charged twice.",
                ComplaintStatus.CLASSIFIED,
                ("delivery", "payment_billing"),
                "synthetic",
                "fixture",
                (),
            ),
            Annotation(
                "synthetic-other",
                "I object to the retailer's new advertising policy.",
                ComplaintStatus.OUT_OF_TAXONOMY,
                (),
                "synthetic",
                "fixture",
                (),
            ),
            Annotation(
                "synthetic-unclear",
                "Well, that was something.",
                ComplaintStatus.UNCERTAIN,
                (),
                "synthetic",
                "fixture",
                (),
            ),
        ]
    )
    return rows
