---
name: checking-counter-evidence
description: Read before running search_counter_evidence or deciding whether papers disagree. What counts as a disagreement and how to record it.
---

# Checking counter-evidence

## Running the search
- `search_counter_evidence` takes a saved claim ID and searches the OTHER papers for passages on the same
  point. Run it on your most important claims, at least one (a coverage rule).
- Choose claims that make a comparison or a strong statement ("X outperforms Y", "Z has no effect").

## Judging what comes back
- Same point, same conditions, different result: a real disagreement. Read the passage in full
  (`read_node`) before deciding.
- Same point, different conditions (other dataset, model size, number of shots, metric): not a
  disagreement. Save it as its own claim with its conditions; the comparison step will line them up.
- A weaker or null result counts too ("no significant gain", "comparable to").
- One paper restating another paper's number is not independent evidence. Check `own_finding`.

## Recording
- Save the other paper's finding as a normal claim from that paper (quote it, `paper_id` = that paper).
  Do not write one claim that merges two papers.
- If nothing relevant comes back, that is a result too; no claim is needed.
