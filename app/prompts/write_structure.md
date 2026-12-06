<!-- Fixed article structure, used by app/write.py when there is no design plan (phase 2). -->
Structure (blocks, in this order):
1. paragraph: a hook, a concrete question or scenario (1-2 sentences).
2. short_answer: 1-2 sentences that answer the topic directly, honest about uncertainty; claim_ids it rests on.
3. heading "What the studies did" + paragraph(s).
4. heading "Where they agree" + paragraph(s).
5. heading "Where they clash" + paragraph(s) and a debate block for each conflict group (left and right
   are one claim each, differences from the group). If there are no conflict groups, write about the
   not_comparable groups instead: what looks comparable but is not, and why (cite the claims).
6. heading "What nobody found" + one gaps block with all gap_ids. The gaps block shows the gaps itself:
   do not restate them in sentences. Any sentence you add here must be an interpretation with claim_ids
   (the claims whose scope shows the limit); a sentence with empty claim_ids must be a pure transition.
7. heading "What it means for you" + paragraph(s) that stay within the evidence, including key caveats.
8. heading "What would change this answer?" + one short paragraph (2-3 sentences) of interpretation
   sentences: what kind of new evidence would change the short answer, drawn only from the gaps, the
   differences in the comparisons and the conditions in the claims. Every one of these sentences has
   kind interpretation and non-empty claim_ids: the claims whose limits it describes (for example, the
   claims that only cover one model size). No new facts, no study names or results not in the claims.
