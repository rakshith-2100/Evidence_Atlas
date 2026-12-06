---
name: finding-limitations
description: Read when covering a paper's limitations (a coverage rule for every paper you save claims from). Where to look, what counts, and how to save limitation claims.
---

# Finding limitations

## Where to look
- Search inside the paper: `search` with `paper_id` and a query such as "limitations", "we do not evaluate",
  "future work" or "fails on". A search with a limitation word counts toward the coverage rule.
- Read sections whose titles mention Limitations, Discussion, Conclusion, Broader impact, Ethics or Safety.
- Also check results passages and table footnotes: caveats are often stated next to the number they qualify
  ("on English benchmarks only", "with 5-shot prompting").

## What counts
- Something the authors state that narrows a finding: data or languages covered, model sizes, benchmarks not
  run, known failure cases, a comparison that is not like-for-like, numbers copied from other papers.
- Not your own criticism. If the paper does not state a limitation for a finding, do not invent one; you may
  report a gap instead (`report_gap`) if the question needs that evidence.

## Saving
- One claim per limitation, starting with "Limitation:", quoting the sentence that states it.
- Name the finding it qualifies, e.g. "Limitation: the speed results were measured on one GPU type only."
  (a made-up example: never reuse it)
- If the paper has no limitations section and the search finds nothing, that is fine: the search itself
  meets the coverage rule.
