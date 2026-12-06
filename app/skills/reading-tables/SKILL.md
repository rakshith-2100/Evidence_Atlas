---
name: reading-tables
description: Read before saving claims from a table. How read_table numbers rows and columns, what to quote, and how to record the conditions a number depends on.
---

# Reading tables

## Reading
- Find tables with `search` and `node_type: "table"`, or from a passage's links (`expand` with `direction: "links"`).
- `read_table` shows each table as:
  - `columns: C0 <header> | C1 <header> | ...`
  - `R0: C0 <value> | C1 <value> | ...` for each row. R0 is the first data row; the header row has no R number.
- Long tables are paged. If the result ends with `[page 1 of N ...]`, read the other pages before you
  conclude that a row or model is missing.

## Saving a claim from a cell
- `evidence_type: "table"`.
- `quote`: the cell value only, copied exactly as shown, e.g. `60.1%` or `45.2`. Do not add the row or column
  name to the quote.
- `table_cell: {"row": R, "col": C}`, using the R and C numbers from `read_table`. Code checks that the quote
  matches that cell; a wrong number gets the claim rejected.
- One evidence item per cell. A comparison needs two items: one cell for each side.

## Writing the claim
- Name the row (model or condition), the column (metric or benchmark), and the value. For example:
  "Model A scores 61.2% on Benchmark B, above Model C's 55.0%." (a made-up example: never reuse it)
- Put the metric in `metric` and the benchmark or dataset in `dataset_or_population`. Put settings from the
  caption or footnotes (shots, model size, decoding) in `conditions`.
- Check the caption and footnotes for what the numbers mean: higher or lower is better, averages, which
  rows were reported by other papers. If the table copies another paper's numbers, set `own_finding: false`.
- Do not compute new numbers (differences, averages) and present them as quoted. If you state a difference,
  quote both cells and say what was compared.
