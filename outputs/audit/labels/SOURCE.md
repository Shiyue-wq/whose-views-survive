# Human labels: provenance

`retention_audit_labels.csv` holds both annotators' labels for the 60 audit pairs (`outputs/audit/audit_sheet.csv`).
Annotator ids are replaced by `A1` / `A2`.

* **A1**: exported from the Retention Audit website (its shared database record). Columns `covered`, `distorted`
  and `notes` are complete; `labelled_at` is the save time.
* **A2**: this annotator's record never reached the shared database, so only `covered` survives. It was read off a
  screenshot of the website's "All pairs" grid, where each cell is coloured by its coverage label. The
  `notes` and `labelled_at` fields are empty. `distorted` is recorded as 0 for every pair (added 2026-11-28):
  the site stores 0 unless the flag is pressed, and A2 recalls pressing it at most once, without knowing for
  which pair. A2's distorted labels, and the distorted agreement computed from them, are therefore approximate.

Both annotators labelled independently and blind to the model scores. The agreement statistics use these
original labels.

**Adjudication (2026-11-28).** The two annotators went through the 30 pairs on which their `covered` labels
differed (`outputs/audit/disagreements_for_adjudication.csv`, which has no model scores) and agreed on one label for
each. The agreed labels are in `adjudicated_labels.csv` (pair_id, both original labels, agreed_covered,
agreed_distorted, note): 11 equal A1's label, 17 equal A2's and 2 lie in between; P051 was agreed to be distorted.
`python main.py` combines them with the 30 pairs both annotators labelled the same way and writes
`human_audit_adjudicated*.csv`.
