# LLM Semantic Role Labeling on Universal PropBank

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-51%20passing-brightgreen)
![Tracking](https://img.shields.io/badge/experiments-Arize%20Phoenix-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

## Summary

**Can a small LLM do PropBank semantic role labeling (SRL) from a prompt alone, and do labelled examples or the verb's frame help?**

<!-- I built a pipeline to test how well a LLM can do semantic role labeling, a classic NLP task that identifies who did what to whom in a sentence. I compared four prompting strategies and tracked every experiment to see what actually improves accuracy. I designed targeted metrics to explain the model's behavior and guide prompt improvements. Giving the model the verb's propbank annotation with few-shot learning worked best and cut labeling errors by more than half. -->

An end-to-end LLM evaluation pipeline to cover:

- **Data engineering:** raw Universal PropBank treebank files turned into a clean benchmark. Spans are rebuilt from dependency trees.
- **Experiment design/Prompt Engineering:** a controlled, seeded ablation of four prompts on `gpt-5-nano`.
- **LLM evaluation/Matrix:** ten code evaluators (bipartite-matched F1 variants, an error taxonomy, validity checks) plus error analysis that explains *why* each prompt fails.
- **LLMOps:** every prompt version, run, latency, cost and score tracked in Arize Phoenix.

**Result:** giving the model the verb's PropBank frame, in the right layout, gives the best prompt (**0.664 strict F1, 0.748 relaxed F1**) and cuts wrong labels from 25-30 to 11. The analysis shows that spans are easy (0.71-0.75 span-only F1 for every prompt). The real bottlenecks are role labels and modifiers (ARGM-\* F1 0.29-0.46).

![Micro F1 by prompt](results/overall_f1.png)

## Experiment tracking in Phoenix

Every experiment runs against the same `srl-100` Phoenix dataset. Evaluator scores, latency, tokens and cost are recorded for each example, so prompts can be compared side by side down to a single sentence:

![Phoenix experiment comparison](docs/phoenix-experiment-compare.png)

Prompts are versioned in Phoenix, so each score can be traced back to the exact prompt and model configuration that produced it:

![Phoenix prompt versions](docs/phoenix-prompt-versions.png)

## The task

Given a sentence with a marked predicate, return every argument span and its PropBank role:

```
Sentence:  What if Google [[Morphed]] Into GoogleOS ?
Frame:     morph.01  ARG0 causer · ARG1 thing changing · ARG2 end state
Output:    {"arguments": [{"role": "ARG1", "span": "Google"},
                          {"role": "ARG2", "span": "Into GoogleOS"}]}
```

**Core roles** (ARG0-5) mean something different for each verb, as defined in its frame. **Modifiers** (ARGM-\*: time, place, negation, ...) mean the same for every verb.

## Results

| Prompt | Strict F1 | Relaxed F1 | Span-only F1 | Core roles F1 | Modifiers F1 | Perfect propositions |
|---|---|---|---|---|---|---|
| Zero-shot | 0.609 | 0.659 | **0.746** | 0.718 | 0.291 | 0.29 |
| Zero-shot, no PropBank format | 0.115 | 0.133 | 0.722 | 0.206 | 0.100 | 0.05 |
| Random few-shot | 0.617 | 0.700 | 0.727 | 0.679 | **0.460** | 0.30 |
| **Frame-aware few-shot** | **0.664** | **0.748** | 0.713 | **0.749** | 0.396 | **0.34** |

Scores are micro-averaged over arguments, with n = 100 propositions and one run per prompt. The same prompt run twice varied by about ±0.04 strict F1, so smaller gaps are not reliable. Full table: [results/summary.csv](results/summary.csv).

### Where the errors come from

![Error breakdown](results/error_breakdown.png)

Each argument is classified as correct, wrong role, wrong boundary, both, missing, or spurious. **Missing arguments** are the largest error for every prompt (46-57 per prompt).

### Core roles vs modifiers

![Core roles vs modifiers](results/role_groups.png)

<details>
<summary><b>More figures</b>: role confusions, labels without the PropBank format, prompt iterations</summary>

![Role confusions](results/role_confusions.png)

The most frequent gold → predicted label swaps among arguments whose span was found exactly. The most common error is ARG1 predicted as ARG0.

![Labels without PropBank format](results/no_format_labels.png)

The labels the model produces when the prompt never mentions PropBank, colored by whether each is a valid PropBank label.

![Prompt iterations](results/prompt_iterations.png)

Strict F1 for every run of the two few-shot prompts across prompt versions. It separates run-to-run spread from real improvement.

</details>

## Key findings

- **The frame helps, but only with the right layout.** The first frame-aware versions scored no better than the baseline. The model treated the frame as a checklist (about 50 spurious arguments) and copied role descriptions as spans. Putting the frame in a labelled block, with the rule "label a role only if the sentence expresses it", fixed both problems: spurious arguments fell to 27 and copied spans to 0.
- **Labels, not spans, are the hard part.** Most errors are missing arguments and wrong labels, not boundaries.
- **Modifiers are the weak spot.** They are optional and not listed in the frame. Few-shot examples help them the most (0.29 → 0.46).
- **The model knows SRL, but not PropBank's label set unless told.** Without the format, it still finds the spans (0.722 span-only F1), but 76% of its labels are its own (Agent, Theme, Patient), and strict F1 falls to 0.115.

## Method

### Data

- **[Universal PropBank](https://github.com/UniversalPropositions/UP-1.0), English Web Treebank** (blogs, emails, reviews, Q&A), loaded from the Hugging Face mirror `dannashao/UniversalPropBank_ENG`.
- **[PropBank frames](https://github.com/propbank/propbank-frames):** about 11,000 rolesets that define what each verb sense's numbered roles mean.

Processing pipeline ([tools.py](tools.py)):

1. **One task per predicate.** Sentences with several predicates are split, and each predicate keeps its own argument column.
2. **Span reconstruction.** Universal PropBank tags only the head word of each argument, so full spans are rebuilt as the head plus its dependency subtree.
3. **Sampling.** A seeded random sample of 100 test propositions is uploaded to Phoenix as `srl-100`, with slicing metadata (sense, sentence length, number of arguments, gold roles).

### Prompts

All PropBank prompts share one five-line system prompt: find the arguments of the `[[marked]]` predicate, label them with PropBank roles (ARG0-ARG5, ARGM-\*, R-\*, C-\*), copy spans exactly, and return JSON.

| Prompt | User message |
|---|---|
| Zero-shot | The sentence only |
| Zero-shot, no format | The same, with every mention of PropBank and its labels removed from the system prompt |
| Random few-shot | 3 training examples in the JSON output format, then the sentence |
| Frame-aware few-shot | The same examples, then the predicate's PropBank frame in a labelled block, then the sentence |

### Evaluation

Predictions are matched one-to-one with gold arguments (maximum bipartite matching), and scores are micro-averaged from summed tp/fp/fn ([evaluators.py](evaluators.py)).

| Evaluator | What it measures |
|---|---|
| `strict_f1` | Same role and exactly the same span |
| `relaxed_f1` | Same role, and the span contains the gold head word |
| `unlabeled_f1` | Exactly the same span, role ignored |
| `token_f1` | F1 over (role, token) pairs, with partial credit for boundaries |
| `perfect_proposition` | The whole argument set is exactly right |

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

1. **Run the experiments with [run.ipynb](run.ipynb).** It builds the `srl-100` dataset in Phoenix, uploads the four prompts, and runs one experiment per prompt. Set `base_url` in its setup cell to your API endpoint.
2. **Analyse the results with [visual.ipynb](visual.ipynb).** It scores the newest finished experiment for each prompt, writes `results/srl-100.jsonl` and `results/summary.csv`, and renders the figures.


## Limitations and next steps

- **Small sample:** 100 propositions with one run per prompt; differences under about 0.05 F1 are within noise. *Next:* run the full test split (2,480 propositions) with repeated runs.
- **Verbs only:** current PropBank also covers noun and adjective predicates (about 25% of the predicates in this data). *Next:* extend the study to them.
- **Gold spans come from dependency subtrees,** which can differ from PropBank's constituent spans. *Next:* trim the predicate's subtree out of the span instead of excluding the proposition.
- **One model:** `gpt-5-nano` only. *Next:* compare other LLMs and a fine-tuned BERT-style SRL baseline.

## License

[MIT](LICENSE)
