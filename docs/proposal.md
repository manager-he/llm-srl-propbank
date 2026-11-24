---
marp: true
paginate: true
---

# Benchmarking LLMs on PropBank Semantic Role Labeling

Project Proposal - 10601
Gene He

---

# Research Objective

How well do Large Language Models perform **Semantic Role Labeling (SRL)** with PropBank annotations?

- Given a sentence and a marked predicate, find each argument span and its role
- Question: does giving the model labeled examples or the verb's frame definition help?

---

# Dataset

- **Evaluation data:** Universal PropBank 1.0, `UP_English-EWT` (English Web Treebank: blogs, emails, reviews, Q&A)
- **Verb frame dictionary:** PropBank Frames, about 11k XML files that map each verb sense (e.g. `morph.01`) to what its arguments mean

---

# Dataset: Size

Each sentence is split into one row per predicate, so one row is one SRL task.

| Split | Rows (predicate tasks) | Columns | Memory |
|-------|-----------------------:|--------:|-------:|
| train | 21,521 | 6 | 6.6 MB |
| dev   |  2,575 | 6 | 740.8 KB |
| test  |  2,480 | 6 | 714.5 KB |

No missing values in any column, in any split.

---

# Dataset: Format

| Column | Type | Content |
|--------|------|---------|
| `id` | str | Task id, e.g. `test0` |
| `metadata` | object | `sent_id`, `raw_sentence`, `sense`, `predicate`, `lemma`, `upos` |
| `verb_marked_sentence` | str | Sentence with the predicate wrapped in `[[ ]]` |
| `frame` | str | PropBank roleset definition for the predicate's sense |
| `gold_argument` | object | List of `{role, span}` with the full argument span |
| `gold_core_argument` | object | List of `{role, span}` with only the head word |

Built from CoNLL-U, where role tags sit only on head words; full spans are rebuilt by following `HEAD` links.

---

# Dataset: One Processed Task

```json
{
  "id": "test0",
  "metadata": {"sense": "morph.01", "predicate": "Morphed",
               "lemma": "morph", "upos": "VERB", ...},
  "verb_marked_sentence": "What if Google [[Morphed]] Into GoogleOS ?",
  "frame": "morph.01 - (cause to) change shape or transform
            ARG0: causer of transformation
            ARG1: thing changing
            ARG2: end state
            ARG3: start state",
  "gold_argument":      [{"role": "ARG1", "span": "Google"},
                         {"role": "ARG2", "span": "Into GoogleOS"}],
  "gold_core_argument": [{"role": "ARG1", "span": "Google"},
                         {"role": "ARG2", "span": "GoogleOS"}]
}
```

`gold_argument` holds the full span; `gold_core_argument` holds the head word (used for relaxed F1)

---

# Dataset: Cleaning Issues

- **Malformed frame XML:** `check.xml` (mismatched tag) and `rend.xml` (unescaped `&`) stop strict XML parsing, so both were patched
- **Mismatches between the data and the frame files:**
  - Light verbs (`have.LV`, `take.LV`, `make.LV`)
  - Informal contractions (`gonna.01`, `wanna.01`, `gotta.01`)

---

# Methodology

Three prompting strategies, each run on the same test tasks:

1. **Zero-shot baseline:** task instructions and the target sentence only. Measures how much the model already knows about PropBank tags.
2. **Random few-shot:** adds labeled training examples to teach span boundaries and output format.
3. **Frame-aware few-shot:** few-shot examples plus the target verb's official PropBank roleset definition.

---

# Methodology: Prompt Engineering

<!-- To be filled in -->
in [tools](../tools.py)

---

# Metrics

- **Strict F1:** a prediction counts only if the word span matches exactly **and** the PropBank label matches
- **Relaxed F1:** a prediction counts if the role and the core head word are right, even if function words at the edges differ

---

# Open Questions

- How much data should we evaluate on: the full test split (2,480 tasks) or a sample?
- Few-shot prompts: how many examples, and should they use the same verb as the target?
