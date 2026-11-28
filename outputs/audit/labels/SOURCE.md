# Human labels: provenance

`retention_audit_labels.csv` holds both annotators' labels for the 60 audit pairs (`outputs/audit/audit_sheet.csv`).
Annotator ids are replaced by `A1` / `A2`.

* **A1**: exported from the Retention Audit website (its shared database record). Columns `covered`, `distorted`
  and `notes` are complete; `labelled_at` is the save time.
* **A2**: this annotator's record never reached the shared database, so only `covered` survives. It was read off a
  screenshot of the website's "All pairs" grid, where each cell is coloured by its coverage label. The
  `distorted`, `notes` and `labelled_at` fields are empty.

Both annotators labelled independently and blind to the model scores. Disagreements have not been adjudicated
yet: `outputs/audit/disagreements_for_adjudication.csv` lists them, without the model scores. After adjudication,
keep this file for the agreement statistics and score the agreed labels on their own with
`python -I src/08_audit.py --design main --summarizer claude-haiku-5.5 --score-labels <agreed.csv>`.
