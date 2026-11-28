---
marp: true
paginate: true
---

# Benchmarking LLMs on PropBank Semantic Role Labeling

Can a small LLM label predicate arguments with PropBank roles from a prompt alone, and do examples or the verb's frame help?

Gene He

---

# The task

Given a sentence and a marked predicate, return each argument span and its PropBank role.

```
Sentence:  What if Google [[Morphed]] Into GoogleOS ?
Frame:     morph.01  ARG0 causer · ARG1 thing changing · ARG2 end state
Gold:      ARG1 = "Google"   ARG2 = "Into GoogleOS"
```

- **Core roles** ARG0-5 mean something different for every verb, defined in its frame
- **Modifiers** ARGM-* (time, place, modal, negation, ...) mean the same for every verb

---

# Data pipeline

- **Universal PropBank 1.0, English Web Treebank:** one task per predicate
- **Only head words are tagged:** spans are rebuilt as head word + dependency subtree
- **Dropped:** light verbs, non-verbal predicates, senses without a PropBank frame
- **Skipped:** 14% of propositions, where the rebuilt span would contain the predicate (relative clauses)
- **Evaluation set:** a seeded random sample of **100 test propositions**, stored as a Phoenix dataset with slicing metadata

---

# Four prompts, one variable at a time

| Prompt | What changes |
|---|---|
| Zero-shot | instructions + sentence |
| Zero-shot, no format | PropBank never mentioned: what does the model do on its own? |
| Random few-shot | + 3 labelled examples in the exact JSON output format |
| Frame-aware few-shot | + the predicate's PropBank frame, in a labelled block |

Model: `gpt-5-nano`; prompts versioned in Phoenix

---

# Evaluation: ten code evaluators

- **F1 family:** strict (exact role + span), relaxed (role + head word), span-only, token-level
  - tp/fp/fn stored per example, so corpus scores are **micro**-averaged
- **Error types:** each argument is correct, wrong role, wrong boundary, both, missing, or spurious
- **Validity:** JSON, labels that are not PropBank roles or not in the frame, spans not copied from the sentence
- **Shared code:** the same functions run in Phoenix experiments, the notebook, and as Phoenix UI evaluators

---

# Results

![w:900](../results/overall_f1.png)

Frame-aware is best on strict (0.664) and relaxed (0.748) F1; one run per prompt, noise ≈ ±0.04

---

# Where the errors come from

![w:1000](../results/error_breakdown.png)

The frame cuts wrong labels from 25-30 to 11; **missing arguments** are the biggest error for every prompt

---

# Core roles vs modifiers

![w:850](../results/role_groups.png)

Modifiers are the weak spot (F1 0.29-0.46 vs 0.68-0.75); examples help them most

---

# Prompt iteration: noise vs real gains

![w:1000](../results/prompt_iterations.png)

- **v2:** the frame-aware model filled every listed role (about 50 spurious arguments) and copied role descriptions as spans
- **v3:** frame in a labelled block plus "label a role only if the sentence expresses it" brought spurious arguments down to 27 and copied spans to 0

---

# Without the format, the model invents labels

![w:800](../results/no_format_labels.png)

Spans are almost as good (0.722 vs 0.746 span-only F1), but 76% of labels are its own

---

# What I learned

- **Labels are the hard part, not spans:** span-only F1 is 0.71-0.75 for every PropBank prompt
- **Prompt layout matters as much as content:** the same frame went from no gain to the best prompt
- **Measure noise before comparing:** two runs of the same prompt differed by 0.04-0.05 F1
- **Check the data:** 14% of rebuilt gold spans contained the predicate, a dependency-to-span conversion artifact

---

# Next steps

- **Repeat runs and use about 300 propositions,** reporting mean ± spread
- **Choose examples deliberately:** cover modal, negation, temporal and discourse modifiers, a non-agentive subject (ARG1 vs ARG0), and an empty output
- **Fix gold spans** instead of skipping: leave out the predicate's branch of the subtree
- **Compare models and same-lemma examples**
