# Complaint annotation guide

Read the review text and choose every complaint it explicitly supports. Sentiment, rating, and complaint category are separate decisions. A review can praise a product and still identify a concrete problem.

Start with `data/labelling/pilot_review_v1.csv`. Preserve `id` and `text`. Use a short consistent reviewer ID, such as `r1`. Use a CSV editor or import every column as text in your spreadsheet. Keep incomplete rows blank. For each completed row, fill in `review_status`, `reviewer_id`, and all ten label columns. Enter a `1` for each chosen label and `0` for every other label.

| Review status | When to use it | Label columns |
| --- | --- | --- |
| `classified` | At least one defined complaint is supported. | Choose all supported categories. Set `none` to 0. |
| `none` | A readable review expresses no complaint. | Set `none` to 1 and all nine categories to 0. |
| `out_of_taxonomy` | A clear complaint falls outside all nine categories. | Set all ten to 0 and note the issue briefly. |
| `uncertain` | The text is readable but there is too little context or a genuine ambiguity. | Set all ten to 0 and note the ambiguity. |
| `unusable` | Spam, corrupt text, or a language the reviewer cannot assess. | Set all ten to 0 and note the reason. |

If a row contains both an in-taxonomy complaint and an unrelated complaint, use `classified` and note the unrelated issue. A short, specific complaint is valid. An unusually long review can carry multiple categories. Avoid copying personal information into notes.

| Category | Boundary | Two synthetic examples |
| --- | --- | --- |
| `delivery` | Problems with shipment, courier, tracking, or delivery location. A wrong item inside the parcel belongs under `not_as_described`. | “The courier left it at another building.” “The parcel is five days late.” |
| `product_quality` | Defect, durability, battery life, or poor build. “Arrived broken” alone supports a defect without a claim about packaging. | “The battery dies in two hours.” “The switch stopped working on day two.” |
| `not_as_described` | Listing mismatch, wrong item, size or colour, or a reported counterfeit. | “I ordered blue and got red.” “The listing says metal, but it is plastic.” |
| `packaging_damage` | Damaged or inadequate packaging, or damage explicitly linked to packaging. | “The outer box was crushed.” “The unpadded parts scratched each other in the box.” |
| `pricing_value` | Price, value, and charges that a seller failed to disclose. Payment errors belong under `payment_billing`. | “It’s overpriced for how little it holds.” “A handling fee appeared at checkout.” |
| `refund_return` | Return refusal, delayed refund, or replacement issue. | “My refund still hasn’t arrived.” “They refused the return within the stated window.” |
| `customer_support` | Poor communication or treatment by customer support. Add a second label when the review also describes the underlying issue. | “The agent hung up on me.” “I waited two weeks for support to answer.” |
| `payment_billing` | Failed payments, duplicate charges, or incorrect invoices. | “I was charged twice.” “Checkout declined every payment attempt.” |
| `usability_setup` | Confusing setup, instructions, interface, or app operation. Add quality only when there is also evidence of a defect. | “The pairing guide skips a step.” “I can’t find brightness in the app.” |
| `none` | Explicitly no complaint in the text, including praise and factual observations. | “The keyboard feels great.” “The parcel contains two cables.” |

Examples of overlap:

- “Great headphones, but the battery dies by lunchtime” is `product_quality`.
- “The parcel arrived late and my card was charged twice” is `delivery` and `payment_billing`.
- “Support mocked me and refused my return” is `customer_support` and `refund_return`.
- “One star” expresses a rating without evidence for a category. Use `uncertain`.
- “I object to the seller’s advertising campaign” is `out_of_taxonomy` when no listing mismatch or other covered issue is stated.

Review disagreement on the pilot before proceeding. For consistency, relabel about 150 rows after a gap using the same reviewer ID on a blank copy. An independent reviewer should use a different ID and work from a blind copy. Keep the original decisions and resolve differences separately.
