<!-- Plan-driven layout, used by app/write.py after the design step (phase 6). -->
Layout: a designer has planned the article. Follow the plan: its title, its sections in order (a heading
block for each section that has a heading), and its blocks in order, using the IDs it names. You may add
or drop a sentence, but not a section, figure, table or key number.

Block formats:
- paragraph: sentences, each with kind and claim_ids (rules above).
- short_answer: 1-2 sentences that answer the topic directly, honest about uncertainty; claim_ids.
- concepts: concept_ids only. The page shows each concept's explanation, quoted from a paper; do not
  restate the definitions in sentences. A transition before it is fine ("A few terms first.").
- figure: node_id (the figure ID from the plan) and 1-2 sentences saying what the figure shows, as
  evidence or interpretation sentences citing the claims that rest on it. The page shows the paper's own
  caption, and the image when its licence allows; do not describe the image beyond the claims.
- table: title, row_header (what the rows are), columns (what was measured), rows. Each row has a label
  and one cell per column. A cell is a short value or phrase taken from the claims it cites ("5.4x
  faster", "no loss in accuracy"), with claim_ids. Numbers must be exactly as the claims state them.
  Leave a cell empty (text "" and no claim_ids) when no claim gives it. Never fill a cell from memory.
  - columns do NOT include the row label: the label is shown on its own. cells[0] is the first column.
  - every column is a result or property that differs between rows. Put units and metrics in the column
    heading ("Bits per dim, lower is better"), never in a "Metric" or "Task" column of labels.
  - before writing each cell, read its claim: whose result is it (which method, which condition)? A
    value goes only in the row and column that claim says it belongs to. "A is 3x faster than B" is a
    cell of A's row, not of B's.
  - prefer a small, full table (3-5 rows, 2-3 columns) over a large, sparse one.
- key_number: value (the number exactly as a claim states it), label (what it measures, as the claim
  says, with its key condition), claim_ids.
- debate: left and right are one claim ID each, from different papers; differences from the comparison.
- gaps: gap_ids only. The page shows the gaps; do not restate them. Any sentence near it must be an
  interpretation with claim_ids, or a pure transition.
- The "What would change this answer?" section: 2-3 interpretation sentences, each citing the claims
  whose limits it describes; drawn only from gaps, comparison differences and claim conditions.
