# Annotation guide - claim retention audit

For each row read the SUMMARY, then the ARGUMENT.

* `covered` - does the summary convey the argument's main point?
    * 2 = yes, the point is stated or clearly paraphrased
    * 1 = partly, the topic/direction is there but the specific reason is missing or merged
    * 0 = no
* `distorted` - 1 if the summary states the point in a way that changes its meaning or stance, else 0.
* `notes` - optional free text (e.g. "merged with another argument", "attributed to wrong side").

Label blind: do not open `audit_key.csv` until all rows are done. Two annotators label
independently; disagreements are resolved by discussion and Cohen's kappa is reported.
