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

- **Source:** Universal PropBank, English Web Treebank; one task per predicate
- **Frames:** each predicate's roleset is retrieved from the PropBank frame files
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
- **Validity:** valid JSON, labels that are not PropBank roles or not in the frame, spans not copied from the sentence

---

# Results

![w:900](../results/overall_f1.png)

Frame-aware is best on strict (0.664) and relaxed (0.748) F1; one run per prompt, noise ≈ ±0.04

---

# Without the format, the model invents labels

![w:800](../results/no_format_labels.png)

Spans are almost as good (0.722 vs 0.746 span-only F1), but 76% of labels are the model's own

---

# Where the errors come from

![w:1000](../results/error_breakdown.png)

The frame cuts wrong labels from 25-30 to 11; **missing arguments** are the biggest error for every prompt

---

# Core roles vs modifiers

![w:850](../results/role_groups.png)

Modifiers are the weak spot (F1 0.29-0.46 vs 0.68-0.75); examples help them most

---

# Others: Prompt iterations and experiment tracking

![w:500](../results/prompt_iterations.png) ![w:500](phoenix-experiment-compare.png)

<!--
- v2: the frame-aware model filled every listed role (about 50 spurious arguments) and copied role descriptions as spans
- v3: frame in a labelled block plus "label a role only if the sentence expresses it" brought spurious arguments down to 27 and copied spans to 0
-->

---

# What I learned

- **Labels are the hard part, not spans:** span-only F1 is 0.71-0.75 for every PropBank prompt
- **Modifiers are much harder than core roles:** ARGM-* F1 is 0.29-0.46 vs 0.68-0.75 for ARG0-5, and modifiers are missed far more often. Likely because they are optional and not listed in the frame
- **Prompt layout matters as much as content:** the same frame went from no gain to the best prompt once it was moved into a labelled block
- **The model knows SRL, but not the label set:** without the PropBank format it finds the spans but invents 76% of its labels

---

# Future work

- **Non-verbal predicates:** the original PropBank covered verbs only, but current frames also include nouns and adjectives; these experiments use verbs only
- **Prompting for modifiers:** list the ARGM-* types with definitions, since they are the weakest group
- **Choose examples deliberately:** e.g. examples with the same predicate or with modifiers, instead of random ones
- **Run the full test split** (2,480 propositions), with gold spans that contain the predicate fixed instead of skipped
- **Compare different LLMs** on the same prompts and evaluators
- **Compare with traditional SRL methods,** such as fine-tuned BERT-based labelers

---

# Appendix: gold spans that contain the predicate

*"Arafat 's death creates a **vacuum** in Palestinian leadership that will not soon be **[[filled]]** ."*

```
vacuum            ← ARG1 head of "filled"
├── a, in Palestinian leadership
└── filled        ← the predicate (relative clause attached to "vacuum")
    └── that · will · not · soon · be     ← its other arguments
```

- **How often:** 5.4% of arguments and 14% of propositions across all splits, mostly relative clauses
- **What we did:** excluded these propositions before sampling, so **`srl-100` contains none (0/100)**
