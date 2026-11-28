# Issues and Findings Log

Running log of data problems, evaluation decisions and experiment findings, grouped by area.
Each entry says whether it is **resolved** or **open**. Results refer to the 100-proposition `srl-100` test sample (gpt-5-nano).

---

## Data

### PropBank frame files contain XML typos (resolved)

A few of PropBank's ~11,000 frame files contain raw XML errors, and Python's strict `xml.etree.ElementTree` parser stops at the first one:

- `propbank-frames/frames/check.xml`, line 304: an `<arg>` tag inside an `<example>` is closed with `</rel>`. Change it to `</arg>`.
- `propbank-frames/frames/rend.xml`, line 38, column 40: an unescaped `&`. Replace it with `&amp;`.

Both errors sit in `<example>` blocks, so the role definitions are intact. The frame repo is not vendored here, so apply these two edits after cloning it.

### Dataset and frame files do not always line up (resolved by filtering)

`DataManager.build_dataset` keeps only propositions it can evaluate against a PropBank frame:

- Light verbs (`have.LV`, `take.LV`, `make.LV`) have no frame: skipped.
- Non-verbal predicates (ADJ, NOUN, AUX) and copular `be.03`: skipped.
- Senses missing from the frame files, such as informal contractions (`gonna.01`, `wanna.01`, `gotta.01`): skipped.
- Column alignment: each predicate is paired with its argument column (`11 + predicate index`) before filtering, so dropping a predicate never shifts the remaining columns.
- Reference and continuation tags (`R-ARG*`, `C-ARG*`) are kept as gold labels.
- Predicates with no arguments are kept (about 3% of propositions).

### Some gold spans contain the predicate (resolved by skipping, not fixed)

Universal PropBank labels only the head word of each argument. The full span is rebuilt as the head plus its dependency subtree. When the predicate itself sits inside that subtree, the span swallows it. This mostly happens with relative clauses and reduced relatives:

> ARG1 of *opposed* = "the peace process , which Sharon had always opposed"

This affects 5.4% of arguments and 14.0% of propositions. The prompt tells the model not to include the predicate, so these propositions can never score perfectly. `aggregate_dataset` now skips them (337 of 2,480 test propositions). A proper fix would leave out the branch containing the predicate and trim edge punctuation, which was tested and works, but it was not needed for a 100-example sample.

### Frames that list a modifier role were rendered wrongly (resolved)

65 of 11,207 rolesets (0.6%) also list a modifier, e.g. `rise.01` has `<role n="m" f="LOC" descr="medium">`. The frame text printed it as `ARGm`, which is not a PropBank label. It now prints `ARGM-LOC: medium`. One of the 100 `srl-100` frames was affected, so the Phoenix dataset was not rebuilt.

### Slicing fields in dataset metadata (resolved)

Each record's metadata now holds fields for filtering and grouping: `sample_id`, `split`, `sent_id`, `sense`, `lemma`, `sentence_length`, `num_arguments`, `gold_roles`, `max_argument_length`. Fields that carried no information (e.g. `upos`, which is always VERB after filtering) were removed.

---

## Evaluation

### Evaluator rebuilt as small, pasteable functions (resolved)

`evaluators.py` (stdlib only) holds ten evaluators: `strict_f1`, `relaxed_f1`, `unlabeled_f1`, `token_f1`, `json_valid`, `invalid_role`, `hallucinated_span`, `span_len_ratio`, `perfect_proposition` and `error_types`. The F1 evaluators store tp/fp/fn in their metadata, so corpus scores are micro-averaged from summed counts. `EVALUATORS` plugs into Phoenix `run_experiment`, and `phoenix_ui_source(name)` prints code that can be pasted into a Phoenix UI code evaluator.

### Corpus-level export and figures (resolved)

`visual.ipynb` scores the newest finished experiment per prompt, exports one row per example to `results/srl-100.jsonl`, and `visualize.py` renders the README figures and `results/summary.csv`.

### Run-to-run noise is about ±0.04 strict F1 (open)

The same prompt run twice moved by +0.039 (random few-shot) and -0.046 (frame-aware) strict F1. On 100 propositions, differences below about 0.05 are not reliable.

Next: use `repetitions=2` or more in `run_experiment` and report mean and spread; use about 300 propositions for final numbers.

---

## Prompting and experiments

### Stale prompt upload (resolved, process lesson)

One upload sent old prompt versions to Phoenix because the notebook kernel had imported `tools.py` before it was edited. The resulting runs re-tested the previous prompts, which is how the run-to-run noise above was measured.

Rule: restart the kernel (or reload `tools`) before `upload_prompt`, and check the stored template before running an experiment.

### Frame-aware prompt over-generated roles (resolved by prompt v3)

With the frame placed after the sentence and no instructions (v2), the frame fixed role labels but hurt everything else:

| Frame-aware | Strict F1 | Wrong role | Spurious args | Frame text copied as spans |
|---|---|---|---|---|
| v2 (2 runs) | 0.619 / 0.573 | 9 / 16 | 48 / 50 | 7 / 3 |
| v3 | 0.664 | 11 | 27 | 0 |

v3 puts the frame in a labelled block before the sentence ("role definitions for this predicate, not text to copy"), adds "label a listed role only if the sentence expresses it; ARGM-* modifiers may be added even if not listed", and shows examples in the exact JSON output format. Frame-aware v3 is now the best prompt on strict F1, relaxed F1 and core-role F1, by about 0.05, which is close to the measured noise.

### Modifiers (ARGM-*) are the weakest role group (open)

Strict F1 on modifiers is 0.29 (zero-shot) to 0.46 (random few-shot), against 0.68-0.75 on core roles. Few-shot examples help modifiers the most. Missing arguments are the largest error type for every prompt (46-57).

Next: choose few-shot examples that cover modal, negation, temporal and discourse modifiers.

### ARG1 predicted as ARG0 is the most common label error (open)

20 arguments with the exact gold span got ARG0 instead of ARG1, usually the subject of a verb describing something that happens to it ("Google morphed"). The frame reduces this. Prompts without a frame have no way to know.

Next: an example with a non-agentive subject, or one short sentence about ARG0 vs ARG1 in the system prompt.

### Without the PropBank format, the model invents its own labels (finding)

The no-format zero-shot prompt finds spans almost as well (unlabeled F1 0.722 vs 0.746), but 76% of its labels are not PropBank labels (Agent 40, Theme 36, Patient 8, ...). Strict F1 drops from 0.609 to 0.115.

### Predicates with no arguments always score 0 (open, minor)

The model always predicts something for the 3% of propositions with no gold arguments.

Next: one few-shot example with an empty `{"arguments": []}` output.
