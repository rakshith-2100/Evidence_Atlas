---
name: reading-figures
description: Read before using view_figure or saving a claim from a figure. Figure readings are estimates; what can be quoted and how to word the claim.
---

# Reading figures

## When to look at a figure
- First check whether the text or a table gives the same result. A number from text or a table is better
  evidence than one read off a chart; use the figure only when the result exists only in the figure.
- `get_outline` marks figures that have an image with `[image available]`. Without an image, only the
  caption can be used.

## view_figure
- Ask one specific question, e.g. "Which line is highest at the right end of the x-axis, and about
  how high?", not "Describe the figure".
- The answer comes from a vision model. It is an ESTIMATE and may be wrong. It is never a quote.

## Saving a claim from a figure
- `evidence_type: "figure"`, `node_id` = the figure, `quote` = words copied exactly from the caption.
- Code stores the vision reading next to the claim and the verifier is told it is an estimate. A claim whose
  only support is a figure reading is at most "partial".
- Say "about" for any value read off the figure, and describe the trend rather than exact values where
  you can: "Accuracy stays about flat as input length grows, then drops." (made-up example)
- Do not state a precise number that appears only in a vision reading.
