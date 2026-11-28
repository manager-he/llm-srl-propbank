"""SRL evaluators `fn(output, reference, input) -> {score, label?, explanation?, metadata?}`; count metadata feeds
`corpus_summary`. Experiments: evaluators=EVALUATORS. Phoenix UI: paste print(phoenix_ui_source("strict_f1"))."""
import json
import re
from collections import Counter

ROLE = re.compile(r"(?:[RC]-)?(?:ARG[0-5A](?:-DSP)?|V|ARGM-(?:ADJ|ADV|CAU|COM|CXN|DIR|DIS|DSP|EXT|GOL|LOC|LVB|MNR|MOD"
                  r"|NEG|PRD|PRP|PRR|PRX|REC|TMP))")
ERROR_TYPES = ("correct", "wrong_role", "wrong_boundary", "wrong_role_boundary", "missing", "spurious")

def _arg(a):
    return {"role": a["role"].strip(), "span": " ".join(a["span"].split())}

def parse_output(output):
    """-> (arguments, error); error is None iff output is {"arguments": [{"role": str, "span": str}, ...]}."""
    if isinstance(output, dict) and "messages" in output:  # chat output from the Phoenix playground
        output = next((m["content"] for m in reversed(output["messages"]) if m.get("role") == "assistant"), None)
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError as exc:
            return [], f"not JSON: {exc.msg}"
    if isinstance(output, dict):
        output = output.get("arguments")
    if not isinstance(output, list):
        return [], "no 'arguments' list"
    args = [_arg(a) for a in output if isinstance(a, dict) and all(isinstance(a.get(k), str) for k in ("role", "span"))]
    return args, None if len(args) == len(output) else f"{len(output) - len(args)} malformed argument(s)"

def _gold(reference):  # gold arguments with full span + head word (gold_core_argument is aligned with gold_argument)
    pairs = zip((reference or {}).get("gold_argument", []), (reference or {}).get("gold_core_argument", []))
    return [{**_arg(a), "head": h["span"]} for a, h in pairs]

def _contains(tokens, sub):
    return bool(sub) and any(tokens[i : i + len(sub)] == sub for i in range(len(tokens) - len(sub) + 1))

def match(pred, gold, ok):
    """Maximum one-to-one matching (augmenting paths) -> [(pred_index, gold_index)]."""
    owner = {}  # gold index -> pred index
    def augment(p, seen):
        for g in range(len(gold)):
            if g not in seen and ok(pred[p], gold[g]):
                seen.add(g)
                if g not in owner or augment(owner[g], seen):
                    owner[g] = p
                    return True
        return False
    for p in range(len(pred)): augment(p, set())
    return [(p, g) for g, p in owner.items()]

def f1(tp, fp, fn):  # nothing to find and nothing predicted is perfect
    return {"score": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0, "metadata": {"tp": tp, "fp": fp, "fn": fn}}

def _rate(bad, total):
    return {"score": len(bad) / total if total else 0.0, "explanation": "; ".join(bad) or None,
            "metadata": {"num": len(bad), "den": total}}

same_role = lambda p, g: p["role"] == g["role"]
same_span = lambda p, g: p["span"] == g["span"]
strict = lambda p, g: same_role(p, g) and same_span(p, g)
relaxed = lambda p, g: same_role(p, g) and g["head"] in p["span"].split()
overlap = lambda p, g: g["head"] in p["span"].split() or _contains(g["span"].split(), p["span"].split())

###################### Evaluators ######################

def _match_f1(ok):
    def evaluate(output, reference=None, input=None):
        pred, gold = parse_output(output)[0], _gold(reference)
        return f1(tp := len(match(pred, gold, ok)), len(pred) - tp, len(gold) - tp)
    return evaluate
strict_f1 = _match_f1(strict)  # same role, exact full span
relaxed_f1 = _match_f1(relaxed)  # same role, span contains the gold head word
unlabeled_f1 = _match_f1(same_span)  # exact full span, role ignored

def token_f1(output, reference=None, input=None):
    """Labeled F1 over (role, token) pairs: partial credit for boundary errors."""
    bag = lambda args: Counter((a["role"], t) for a in args for t in a["span"].split())
    pred, gold = bag(parse_output(output)[0]), bag(_gold(reference))
    return f1(tp := sum((pred & gold).values()), sum(pred.values()) - tp, sum(gold.values()) - tp)

def json_valid(output, reference=None, input=None):
    return {"score": float(parse_output(output)[1] is None), "explanation": parse_output(output)[1]}

def invalid_role(output, reference=None, input=None):
    """Share of roles outside the PropBank label set, or core roles the frame does not define."""
    pred, frame = parse_output(output)[0], set(re.findall(r"- (ARG\d):", (input or {}).get("frame", "")))
    bad = lambda role: not ROLE.fullmatch(role) or bool(frame and set(re.findall(r"ARG\d", role)) - frame)
    return _rate([a["role"] for a in pred if bad(a["role"])], len(pred))

def hallucinated_span(output, reference=None, input=None):
    """Share of spans that are not a contiguous copy from the sentence."""
    tokens = (input or {}).get("verb_marked_sentence", "").replace("[[", "").replace("]]", "").split()
    pred = parse_output(output)[0]
    return _rate([a["span"] for a in pred if not _contains(tokens, a["span"].split())], len(pred))

def span_len_ratio(output, reference=None, input=None):
    """Predicted / gold span tokens over role+head matched arguments (>1 too long, <1 too short)."""
    pred, gold = parse_output(output)[0], _gold(reference)
    pairs = match(pred, gold, relaxed)
    num = sum(len(pred[p]["span"].split()) for p, _ in pairs)
    den = sum(len(gold[g]["span"].split()) for _, g in pairs)
    return {"score": num / den if den else None, "metadata": {"num": num, "den": den}}

def perfect_proposition(output, reference=None, input=None):
    return {"score": float(strict_f1(output, reference)["score"] == 1.0)}  # F1 = 1 iff no fp and no fn

def error_types(output, reference=None, input=None):
    """Classify every predicted and gold argument into one of ERROR_TYPES.

    Arguments are paired in stages, strictest first; once paired, an argument is removed and cannot be paired
    again in a later stage. "Overlap" means the predicted span contains the gold head word, or lies entirely
    inside the gold span.

      correct              same role, exactly the same span                 gold ARG0 "The dog" / pred ARG0 "The dog"
      wrong_role           exactly the same span, different role            gold ARG0 "The dog" / pred ARG1 "The dog"
      wrong_boundary       same role, overlapping but not identical span    gold ARG0 "The dog" / pred ARG0 "dog"
      wrong_role_boundary  different role and overlapping, inexact span     gold ARG0 "The dog" / pred ARG1 "dog"
      missing              gold argument left unpaired (false negative)     gold ARGM-TMP "yesterday" / no prediction
      spurious             predicted argument left unpaired (false positive) no gold / pred ARGM-LOC "home"

    Each error type counts one paired argument (a pair of one prediction and one gold argument), except missing
    and spurious, which count a single gold or predicted argument.
    score = total number of errors (excluding correct), label = the most frequent error type ("none" if no errors),
    metadata = the count of each type, summed over the corpus by `corpus_summary` as errors.<type>.
    """
    pred, gold, counts = parse_output(output)[0], _gold(reference), {}
    stages = [("correct", strict), ("wrong_role", same_span),
              ("wrong_boundary", lambda p, g: same_role(p, g) and overlap(p, g)), ("wrong_role_boundary", overlap)]
    for name, ok in stages:  # each stage only sees arguments that earlier stages left unpaired
        pairs = match(pred, gold, ok)
        counts[name] = len(pairs)
        pred = [a for i, a in enumerate(pred) if i not in {p for p, _ in pairs}]
        gold = [a for i, a in enumerate(gold) if i not in {g for _, g in pairs}]
    counts.update(missing=len(gold), spurious=len(pred))
    errors = {k: v for k, v in counts.items() if k != "correct" and v}
    return {"score": float(sum(errors.values())), "label": max(errors, key=errors.get) if errors else "none",
            "metadata": counts}

EVALUATORS = {"strict_f1": strict_f1, "relaxed_f1": relaxed_f1, "unlabeled_f1": unlabeled_f1, "token_f1": token_f1,
              "json_valid": json_valid, "invalid_role": invalid_role, "hallucinated_span": hallucinated_span,
              "span_len_ratio": span_len_ratio, "perfect_proposition": perfect_proposition, "error_types": error_types}

def evaluate_all(output, reference, input=None):
    """Run every evaluator -> flat row: `name` = score, `name.label`, `name.<count>`."""
    row = {}
    for name, fn in EVALUATORS.items():
        result = fn(output, reference, input)
        row |= {name: result["score"], **({f"{name}.label": result["label"]} if "label" in result else {})}
        row |= {f"{name}.{k}": v for k, v in result.get("metadata", {}).items()}
    return row

def corpus_summary(rows):
    """Micro F1 from summed tp/fp/fn (plus macro mean), sum(num) / sum(den) for rates, else the mean."""
    total = lambda key: sum(r.get(key) or 0 for r in rows)
    summary = {"n": len(rows)}
    for name in EVALUATORS:
        scores = [r[name] for r in rows if r.get(name) is not None and r[name] == r[name]]  # skip None / NaN
        summary[name] = sum(scores) / len(scores) if scores else None
        if any(f"{name}.tp" in r for r in rows):
            summary[f"{name} (macro)"] = summary[name]
            summary[name] = f1(total(f"{name}.tp"), total(f"{name}.fp"), total(f"{name}.fn"))["score"]
        elif any(f"{name}.den" in r for r in rows):
            summary[name] = total(f"{name}.num") / total(f"{name}.den") if total(f"{name}.den") else None
    return summary | {f"errors.{t}": total(f"error_types.{t}") for t in ERROR_TYPES}

def phoenix_ui_source(name):
    """Paste-ready Phoenix UI code evaluator: this file plus a top-level `evaluate` that calls evaluator `name`."""
    head = "def evaluate(output, reference=None, input=None, metadata=None):\n"
    return f"{open(__file__).read()}\n{head}    return {name}(output, reference, input)\n"
