# LLM Semantic Role Labeling on Universal PropBank

![Micro F1 by prompt](results/overall_f1.png)

How well can a small LLM do PropBank **semantic role labeling (SRL)** from a prompt alone, and do labelled examples or the verb's PropBank frame help?

Given a sentence with a marked predicate, the model must return every argument span and its PropBank role:

```
Sentence:  What if Google [[Morphed]] Into GoogleOS ?
Output:    {"arguments": [{"role": "ARG1", "span": "Google"},
                          {"role": "ARG2", "span": "Into GoogleOS"}]}
```

Four prompting strategies are compared on 100 randomly sampled test propositions with `gpt-5-nano`. Experiments are tracked in [Arize Phoenix](https://github.com/Arize-ai/phoenix) and scored by ten code evaluators.

## Results at a glance

| Prompt | Strict F1 | Relaxed F1 | Span-only F1 | Core roles F1 | Modifiers F1 | Perfect propositions |
|---|---|---|---|---|---|---|
| Zero-shot | 0.609 | 0.659 | **0.746** | 0.718 | 0.291 | 0.29 |
| Zero-shot, no PropBank format | 0.115 | 0.133 | 0.722 | 0.206 | 0.100 | 0.05 |
| Random few-shot | 0.617 | 0.700 | 0.727 | 0.679 | **0.460** | 0.30 |
| **Frame-aware few-shot** | **0.664** | **0.748** | 0.713 | **0.749** | 0.396 | **0.34** |

Micro-averaged over arguments; n = 100 propositions, one run per prompt. The same prompt run twice varied by about ±0.04 strict F1, so gaps smaller than that are not reliable. Full table: [results/summary.csv](results/summary.csv).

## Figures

<!-- ![Micro F1 by prompt](results/overall_f1.png) -->

Micro F1 for each prompt under four matching rules, from strict (exact role and span) to unlabeled (span only, role ignored).

![Error breakdown](results/error_breakdown.png)

Every argument classified as correct, wrong role, wrong boundary, both, missing, or spurious, showing which kind of mistake dominates each prompt.

![Core roles vs modifiers](results/role_groups.png)

Strict F1 computed separately for verb-specific core roles (ARG0-5) and general modifiers (ARGM-*), showing which role types are hardest.

![Role confusions](results/role_confusions.png)

The most frequent gold → predicted label swaps among arguments whose span was found exactly, showing where role labeling goes wrong.

![Labels without PropBank format](results/no_format_labels.png)

The role labels the model produces when the prompt never mentions PropBank, colored by whether each is a valid PropBank label.

![Prompt iterations](results/prompt_iterations.png)

Strict F1 of every run of the two few-shot prompts across prompt versions, separating run-to-run spread from real improvement.

## Key findings

- **The frame helps, but only with the right layout.** Frame-aware few-shot is best on strict, relaxed and core-role F1 and has the fewest wrong labels (11 vs 25-30). Its first versions scored no better than the baseline: the model treated the frame as a checklist (about 50 spurious arguments) and copied role descriptions as spans. Placing the frame in a labelled block and telling the model to label a role only if the sentence expresses it fixed both.
- **Labels, not spans, are the hard part.** All PropBank-format prompts find spans about equally well (span-only F1 0.71-0.75). Most errors are missing arguments (46-57 per prompt) and wrong labels, and the most frequent label error is ARG1 predicted as ARG0.
- **Modifiers are the weak spot.** ARGM-* F1 is 0.29-0.46 against 0.68-0.75 for core roles. Few-shot examples help modifiers the most.
- **The model knows PropBank only when asked.** Without the format in the prompt, it still finds the spans (0.722) but 76% of its labels are its own (Agent, Theme, Patient), and strict F1 falls to 0.115.


## Method

### Data

- **[Universal PropBank 1.0](https://github.com/UniversalPropositions/UP-1.0), English Web Treebank** (blogs, emails, reviews, Q&A), loaded from the Hugging Face mirror `dannashao/UniversalPropBank_ENG`.
- **[PropBank frames](https://github.com/propbank/propbank-frames)**: about 11,000 rolesets that define what each verb sense's numbered roles mean (e.g. `morph.01`: ARG0 causer, ARG1 thing changing).

Each sentence is split into one task per predicate. Universal PropBank tags only the head word of each argument, so full spans are rebuilt from the dependency tree (head word plus its subtree). Light verbs, non-verbal predicates and senses without a frame are dropped. Propositions whose rebuilt span would contain the predicate (14%) are skipped. The evaluation set is a seeded random sample of 100 test propositions. Details are in [issues.md](issues.md).

### Prompts

All PropBank prompts share one five-line system prompt: find the arguments of the `[[marked]]` predicate, label them with PropBank roles (ARG0-ARG5, ARGM-\*, R-\*, C-\*), copy spans exactly, and return JSON.

| Prompt | User message |
|---|---|
| Zero-shot | the sentence only |
| Zero-shot, no format | the same, with every mention of PropBank and its labels removed from the system prompt |
| Random few-shot | 3 training examples in the JSON output format, then the sentence |
| Frame-aware few-shot | the same examples, then the predicate's PropBank frame in a labelled block ("role definitions, not text to copy; label a listed role only if the sentence expresses it; ARGM-\* may be added"), then the sentence |

### Evaluation

Predictions are matched one-to-one with gold arguments (maximum bipartite matching), and scores are micro-averaged from summed tp/fp/fn.

| Evaluator | What it measures |
|---|---|
| `strict_f1` | same role and exactly the same span |
| `relaxed_f1` | same role and the span contains the gold head word |
| `unlabeled_f1` | exactly the same span, role ignored |
| `token_f1` | F1 over (role, token) pairs, giving partial credit for boundaries |
| `perfect_proposition` | the whole argument set is exactly right |
| `error_types` | each argument classified as correct, wrong role, wrong boundary, both, missing, or spurious |
| `json_valid`, `invalid_role`, `hallucinated_span`, `span_len_ratio` | output validity, labels that are not PropBank roles or not in the frame, spans not copied from the sentence, and predicted vs gold span length |

## Reproduce

Requires Python 3.11 and an OpenAI-compatible API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python load_dataset.py                                         # Universal PropBank splits -> data/
git clone https://github.com/propbank/propbank-frames          # frame files -> propbank-frames/
# fix two XML typos in the frame files first: see issues.md, "PropBank frame files contain XML typos"

echo "API_KEY=<your key>" > .env
phoenix serve                                                  # Phoenix UI at http://localhost:6006
```

Then:

1. **Run the experiments with `run.ipynb`.** It builds the `srl-100` dataset in Phoenix, uploads the four prompts, and runs one Phoenix experiment per prompt. Set `base_url` in its setup cell to your API endpoint.
2. **Analyse the results with `visual.ipynb`.** It scores the newest finished experiment per prompt, writes `results/srl-100.jsonl` and `results/summary.csv`, and renders the figures.

Run `pytest` for the tests.

## Project structure

| Path | Contents |
|---|---|
| `tools.py` | `DataManager` (CoNLL-U parsing, span rebuilding, filtering, sampling, frame text) and the prompt classes |
| `evaluators.py` | the ten evaluators, `EVALUATORS` for Phoenix, and `corpus_summary` for micro scores |
| `visualize.py` | the result figures and `summary.csv` |
| `run.ipynb` | Phoenix dataset, prompt upload and experiments |
| `visual.ipynb` | dataset statistics, corpus-level analysis and figures |
| `issues.md` | data problems, evaluation decisions and experiment findings |
| `docs/` | project proposal and presentation slides (Marp) |
| `tests/` | data, prompt and evaluator tests |

## Limitations

- **Small sample:** 100 propositions with one run per prompt; differences under about 0.05 F1 are within run-to-run noise.
- **Gold spans are rebuilt from dependency subtrees,** which can differ from PropBank's original constituent spans; the 14% of propositions where this swallows the predicate are excluded.
- **One model:** `gpt-5-nano` only.
