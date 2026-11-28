
# Typos in PropBank

PropBank's ~11,000+ frame files were edited over two decades by human annotators, and a tiny handful contain raw XML typos:

check.xml (mismatched tag): Inside one of the <example> sentences, an annotator opened an <arg> tag and accidentally closed it with </rel> instead of </arg>. Because <example> blocks appear after the <roles> definitions, the actual ARG0/ARG1 role descriptions in check.xml are still completely intact.

rend.xml (invalid token): Usually triggered by an unescaped & (e.g., & instead of &amp;) or a stray control character on that line.

Python's built-in xml.etree.ElementTree is a strict parser—it halts the entire loop on the first malformed file it encounters.

Fix:
propbank-frames/frames/check.xml (Line 304): Change the closing </rel> at the end of the <arg ...> line to </arg>.

propbank-frames/frames/rend.xml (Line 38, Column 40): Replace the stray unescaped & (or invalid symbol) at column 40 with &amp; (or delete it, since it sits inside an <example> text block rather than the role definitions).


# Incompatible between dataset and propbank frame

* Light Verbs (*.LV, e.g., have.LV, take.LV, make.LV):
* Non-Verbs & Auxiliaries (ADJ, NOUN, AUX):
* Informal Web Contractions (gonna.01, wanna.01, gotta.01):
* Zero-Argument Predicates (len(gold_arguments) == 0):
* The Column-Alignment Trap (Crucial Parser Bug to Avoid):
* Reference & Continuation Tags (R-ARG*, C-ARG*):


# Store slicing fields in dataset metadata

pass fields like predicate lemma, sentence length, number of arguments, … into dataset so that we can filter or group by them.

# update evaluator

add tp, fp, fn in metadata, 

add several small evaluators
json_valid, invalid_role, hallucinated_span, unlabeld_f1, token_f1, span_len_ratio, perfect_proposition, error_types


# Export the results for corpus-level analysis

one cell to show results

# Results on srl-100: unexpected findings (2026-11-28)

Scores below are strict micro F1 on the 100-proposition `srl-100` dataset (gpt-5-nano).

| Experiment (UTC start) | Strict | Relaxed | Core F1 | ARGM F1 | Wrong role | Missing | Spurious |
|---|---|---|---|---|---|---|---|
| zero-shot 18:04 | 0.609 | 0.659 | 0.718 | 0.291 | 30 | 57 | 20 |
| random few-shot 20:49 | 0.605 | 0.675 | 0.657 | 0.472 | 30 | 45 | 24 |
| random few-shot 21:32 (same prompt) | 0.644 | 0.708 | 0.701 | 0.504 | 31 | 35 | 24 |
| frame-aware 20:55 | 0.619 | 0.693 | 0.708 | 0.324 | 9 | 60 | 48 |
| frame-aware 21:39 (same prompt) | 0.573 | 0.662 | 0.657 | 0.296 | 16 | 53 | 50 |

## 1. The updated few-shot prompts were never tested

The Phoenix prompt versions uploaded at 21:31 are byte-identical to the 20:48 versions. They still use the old layout (frame after the sentence, no "Frame (...)" header) and the old `Example Arguments: ARG0 = ...` text examples, not the JSON examples. The notebook kernel had imported `tools.py` before it was edited, so `upload_prompt` sent the old classes.

Fix: restart the kernel (or `importlib.reload(tools)`) before uploading, and print or diff the uploaded template before running an experiment.

## 2. Run-to-run noise is about ±0.04 strict F1

Because the 21:3x runs repeat the 20:4x/20:5x prompts exactly, they measure noise: random few-shot moved +0.039 and frame-aware moved -0.046 with no prompt change. On 100 propositions, differences under about 0.05 are not meaningful, so "frame-aware is worse than zero-shot" is not established by these runs (frame-aware averages 0.596 over two runs vs 0.609 for one zero-shot run).

Fix: use `repetitions=2` or 3 in `run_experiment` and report the mean and spread; grow the dataset to about 300 propositions for final numbers.

## 3. The frame fixes role labels but causes over-generation (consistent in both runs)

What is unexpected is that the frame does not help overall even though it does what it should for labels: wrong-role errors drop from about 30 to 9-16. The gain is cancelled by:

- Spurious core roles: 35-36 unmatched predicted core arguments vs 14-16 for random few-shot (top: ARG0, ARG1, ARG2). The model fills roles the frame lists even when the sentence does not express them.
- Missed modifiers: ARGM F1 0.30-0.32 vs 0.47-0.50 for random few-shot (40-47 missed ARGM vs 26-30). The frame lists only core roles, so the model focuses on them.
- Frame text copied as spans: 7 and 3 spans per run are frame descriptions (`sender`, `teacher`, `subject`, ...), not sentence text.
- Replies of `{"error": "Please provide the sentence ..."}`: 10 in the 20:35 run, 0 and 1 in the two runs above. The model takes the frame, placed after the sentence, as the input.

## Proposed fixes (one change per experiment)

1. Upload the new layout that is already in `tools.py` (frame under a labelled header, sentence last, JSON examples), after a kernel restart. This targets the copied spans, the "please provide a sentence" replies, and part of the over-generation.
2. Say in the frame header that roles should be labelled only if the sentence expresses them, e.g. "label a role only if the sentence expresses it". This targets the spurious core roles.
3. Pick few-shot examples so that at least one has fewer arguments than its frame lists, and at least two have ARGM modifiers. Examples then show that frames are not checklists and that modifiers are expected. This targets spurious core roles and missed ARGM.
4. Optional: show each example's own frame next to it in the frame-aware prompt, so the examples demonstrate how to use a frame (including leaving roles out).
5. Re-run with `repetitions=2` and compare only differences larger than the measured spread.
