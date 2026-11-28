import inspect
import json

import pytest
from conllu import parse

from evaluators import EVALUATORS, corpus_summary, evaluate_all, parse_output, phoenix_ui_source
from tools import DataManager

REF = {
    "gold_argument": [{"role": "ARG0", "span": "The dog"}, {"role": "ARG1", "span": "cats"}],
    "gold_core_argument": [{"role": "ARG0", "span": "dog"}, {"role": "ARG1", "span": "cats"}],
}
INPUT = {"verb_marked_sentence": "The dog [[chased]] cats", "frame": "Frame:\n  - ARG0: chaser\n  - ARG1: thing chased"}


def out(*args):
    return {"arguments": [{"role": r, "span": s} for r, s in args]}


def run(name, output, reference=REF, input=INPUT):
    return EVALUATORS[name](output, reference, input)


@pytest.mark.parametrize("output", [
    out(("ARG0", "The dog")),
    json.dumps(out(("ARG0", "The dog"))),
    [{"role": "ARG0", "span": "The dog"}],
    {"messages": [{"role": "assistant", "content": json.dumps(out(("ARG0", "The  dog ")))}]},
])
def test_parse_output_accepts_all_task_output_shapes(output):
    assert parse_output(output) == ([{"role": "ARG0", "span": "The dog"}], None)


@pytest.mark.parametrize("output", ["Could you give me the sentence?", {"answer": []}, {"arguments": "ARG0"}, None])
def test_parse_output_rejects_unusable_output(output):
    arguments, error = parse_output(output)
    assert arguments == [] and error


def test_json_valid_flags_malformed_items_but_keeps_good_ones():
    output = {"arguments": [{"role": "ARG0", "span": "The dog"}, {"role": "ARG1"}]}
    assert parse_output(output)[0] == [{"role": "ARG0", "span": "The dog"}]
    assert run("json_valid", output)["score"] == 0.0
    assert run("json_valid", out(("ARG0", "The dog")))["score"] == 1.0


def test_f1_family():
    assert run("strict_f1", out(("ARG0", "The dog"), ("ARG1", "dog")))["metadata"] == {"tp": 1, "fp": 1, "fn": 1}
    assert run("strict_f1", out(("ARG0", "The dog"), ("ARG0", "The dog")))["metadata"] == {"tp": 1, "fp": 1, "fn": 1}
    assert run("relaxed_f1", out(("ARG0", "a dog"), ("ARG1", "cats")))["score"] == 1.0
    assert run("relaxed_f1", out(("ARG1", "a dog")))["metadata"] == {"tp": 0, "fp": 1, "fn": 2}
    assert run("unlabeled_f1", out(("ARG1", "The dog"), ("ARG0", "cats")))["score"] == 1.0
    assert run("token_f1", out(("ARG0", "dog"), ("ARG1", "cats")))["metadata"] == {"tp": 2, "fp": 0, "fn": 1}


def test_f1_edge_cases():
    assert run("strict_f1", out(), {"gold_argument": [], "gold_core_argument": []})["score"] == 1.0
    assert run("strict_f1", "not json")["metadata"] == {"tp": 0, "fp": 0, "fn": 2}


def test_invalid_role_checks_label_set_and_frame():
    output = out(("ARG0", "x"), ("ARG3", "x"), ("ARGM-FOO", "x"), ("R-ARG1", "x"), ("ARGM-TMP", "x"))
    assert run("invalid_role", output)["metadata"] == {"num": 2, "den": 5}  # ARG3 not in frame, ARGM-FOO not a label


def test_hallucinated_span_requires_contiguous_copy():
    output = out(("ARG0", "The dog"), ("ARG1", "The cats"), ("ARG1", "dogs"))
    assert run("hallucinated_span", output)["metadata"] == {"num": 2, "den": 3}


def test_span_len_ratio_over_head_matched_arguments():
    assert run("span_len_ratio", out(("ARG0", "dog"), ("ARG1", "cats")))["metadata"] == {"num": 2, "den": 3}
    assert run("span_len_ratio", out())["score"] is None


def test_perfect_proposition():
    assert run("perfect_proposition", out(("ARG1", "cats"), ("ARG0", "The dog")))["score"] == 1.0
    assert run("perfect_proposition", out(("ARG0", "The dog")))["score"] == 0.0


def test_error_types_classifies_every_argument():
    tmp = [{"role": "ARGM-TMP", "span": "yesterday"}]
    ref = {"gold_argument": REF["gold_argument"] + tmp, "gold_core_argument": REF["gold_core_argument"] + tmp}
    result = run("error_types", out(("ARG0", "dog"), ("ARG2", "cats"), ("ARGM-LOC", "home")), ref)
    assert result["metadata"] == {
        "correct": 0, "wrong_role": 1, "wrong_boundary": 1, "wrong_role_boundary": 0, "missing": 1, "spurious": 1,
    }
    assert result["score"] == 4.0


def test_evaluators_have_valid_phoenix_signatures():
    from phoenix.client.resources.experiments.evaluators import validate_evaluator_signature

    for fn in EVALUATORS.values():
        validate_evaluator_signature(inspect.signature(fn))


@pytest.mark.parametrize("name", EVALUATORS)
def test_phoenix_ui_source_runs_standalone_like_the_phoenix_harness(name):
    namespace = {"_inputs": {"output": out(("ARG0", "The dog")), "reference": REF, "input": INPUT, "metadata": {}}}
    exec(phoenix_ui_source(name) + "\n_result = evaluate(**_inputs)", namespace)  # fresh namespace, no __file__
    assert json.loads(json.dumps(namespace["_result"])) == EVALUATORS[name](out(("ARG0", "The dog")), REF, INPUT)


def test_corpus_summary_uses_micro_counts():
    summary = corpus_summary([evaluate_all(out(("ARG0", "The dog"), ("ARG1", "cats")), REF, INPUT), evaluate_all("garbage", REF, INPUT)])
    assert summary["strict_f1"] == pytest.approx(4 / 6)
    assert summary["strict_f1 (macro)"] == 0.5
    assert summary["json_valid"] == 0.5
    assert summary["errors.missing"] == 2


def test_preprocess_includes_ud_argument_heads_and_slicing_metadata():
    manager = DataManager.__new__(DataManager)
    manager.get_roleset_text = lambda roleset_id: "frame"
    sentence = parse(
        "1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_\n"
        "2\tdog\tdog\tNOUN\tNN\t_\t3\tnsubj\t_\t_\n"
        "3\tchased\tchase\tVERB\tVBD\t_\t0\troot\t_\t_\n"
        "4\tcats\tcat\tNOUN\tNNS\t_\t3\tobj\t_\t_"
    )
    data = {"ud": sentence[0], "srl": {"token_index": 2, "sense": "chase.01", "labels": ["_", "ARG0", "V", "ARG1"]}, "split": "test"}

    result = manager._preprocess("sample", data)

    assert result["gold_argument"] == REF["gold_argument"]
    assert result["gold_core_argument"] == REF["gold_core_argument"]
    assert result["metadata"] == {
        "sample_id": "sample", "split": "test", "sent_id": None, "sense": "chase.01", "lemma": "chase",
        "sentence_length": 4, "num_arguments": 2, "gold_roles": ["ARG0", "ARG1"], "max_argument_length": 2,
    }
