# The receipt

`evalrecount audit` writes one JSON file. Anyone can check it with `evalrecount verify RECEIPT RECORD`, without a model or a GPU, while the published log is online.

| Field | What it holds | Why |
|---|---|---|
| `receipt_schema`, `evalrecount`, `created` | Version of this format, version of the tool, time in UTC | So that later versions can still read it. |
| `record.source`, `record.source_commit` | Hub dataset and commit of the published log | A third party fetches exactly the same snapshot. `verify` opens this commit, not the newest one. |
| `record.log_sha256` | SHA-256 of the per-item log | The receipt belongs to one log and no other. |
| `record.name`, `record.metric`, `record.claimed`, `record.items` | Which announced number was tested, and over how many items | One record often announces several numbers. |
| `not_stated_in_record` | Recipe fields the publisher left out | The reader sees what had to be assumed. |
| `scorer_revision` | Revision of the benchmark's own scorer, for IFEval and IFBench | The same answers can score differently under another version. |
| `seed.source`, `seed.round`, `seed.value` | The one [drand](https://drand.love) round that belongs to this log | See below. |
| `settings.margin`, `settings.alpha` | 0.03 and 0.05 | The rule behind the verdict. `verify` refuses other values. |
| `stack.model_file`, `stack.model_sha256`, `stack.weights` | The local model file, and how it compares with the original checkpoint | Shows whether it was a faithful copy, a compressed copy, or not checked. |
| `stack.engine`, `stack.platform`, `stack.gpu_layers`, `stack.slots` | How the answers were made. `slots` is the number of questions answered at the same time. | The same model can answer differently on another engine, on another machine, or with other prompts in the batch. |
| `stack.auditor` | A name, if the checker gave one with `--auditor` | |
| `items[]` | `key`, `passed` and `response_sha256`, in audit order. For IFEval and IFBench the key is the prompt hash and the last field is the hash of the full answer. For ARC-Challenge the key is the row number, the hash covers the chosen letter, and `distance` is the mean gap to the logged log-probabilities. | With the published log, everything the verdict is computed from. |
| `outcomes.run`, `outcomes.passed`, `outcomes.sha256` | Totals, and a hash over `items` | An edited list is refused. |
| `verdict` | The verdict, and after how many items it was reached | Recomputed by `verify`. |

## The order

The order of the items comes from SHA-256 of `log_sha256` and `seed.value`. The value is the first drand round after the midnight UTC that follows the commit which last changed the log file. Its author could not know it when the log was published. This takes the commit date on the Hub as true. An author who can push a commit with an older date could look the value up first. Every checker of that log must use the same round, and `verify` refuses any other. A receipt made with `--offline` has no round. `verify` refuses it too, unless the reader passes `--accept-offline`.

An author could change the log day after day until its order looks lucky. Each try is a new commit with a new hash, and the dataset history shows it.

## What `verify` cannot do

It refuses a receipt when the log, the announced score, the order, the outcomes or the verdict do not fit together, or when the drand value is not the published one. It cannot show that the model was really run, or that no other audit was hidden. For the first, a second person has to run the audit.
