# SRL

Benchmarking Semantic Role Labeling task using LLMs

## Research Questions

* how much knowledge state of art llm has for SRL
* how much improvement with few-shot prompting and frame-aware prompting
* how is the overall performance on open-source Universal PropBank

## Evaluation Metrics

Metics: Strict F1 Score (exact word span boundaries), Relaxed F1 Score (only ).

## Results

Four prompts evaluated on 100 randomly sampled Universal PropBank test propositions (gpt-5-nano). Full numbers: [results/summary.csv](results/summary.csv).

![Micro F1 by prompt](results/overall_f1.png)

Micro F1 for each prompt under four matching rules, from strict (exact role and span) to unlabeled (span only, role ignored).

![Error breakdown](results/error_breakdown.png)

Every argument classified as correct, wrong role, wrong boundary, both, missing, or spurious, showing which kind of mistake dominates each prompt.

![Core roles vs modifiers](results/role_groups.png)

Strict F1 computed separately for verb-specific core roles (ARG0-5) and general modifiers (ARGM-*), showing which role types are hardest.

![Role confusions](results/role_confusions.png)

The most frequent gold → predicted label swaps among arguments whose span was found exactly, showing where role labeling goes wrong.

![Labels without PropBank format](results/no_format_labels.png)

The role labels the model produces when the prompt never mentions PropBank, colored by whether each is a valid PropBank label.


## Experiment

Zero-shot baseline
Random few-shot
Frame-Aware Few-shot