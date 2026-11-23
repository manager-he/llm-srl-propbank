from conllu import parse

from tools import DataManager, Evaluator


def test_strict_f1_requires_same_role_and_exact_span():
    evaluator = Evaluator()
    predict = [{"role": "ARG0", "span": "the dog"}]

    assert evaluator.strict_F1(predict, [{"role": "ARG0", "span": "the dog"}]) == 1.0
    assert evaluator.strict_F1(predict, [{"role": "ARG0", "span": "dog"}]) == 0.0
    assert evaluator.strict_F1(predict, [{"role": "ARG1", "span": "the dog"}]) == 0.0


def test_relaxed_f1_matches_same_role_and_gold_head():
    evaluator = Evaluator()
    predict = [{"role": "ARG0", "span": "a dog"}]

    assert evaluator.relaxed_F1(predict, [{"role": "ARG0", "span": "dog"}]) == 1.0
    assert evaluator.relaxed_F1(predict, [{"role": "ARG1", "span": "dog"}]) == 0.0
    assert evaluator.relaxed_F1(predict, [{"role": "ARG0", "span": "cat"}]) == 0.0


def test_preprocess_includes_ud_argument_heads():
    manager = DataManager.__new__(DataManager)
    manager.get_roleset_text = lambda roleset_id: "frame"
    sentence = parse(
        "1\tThe\tthe\tDET\tDT\t_\t2\tdet\t_\t_\n"
        "2\tdog\tdog\tNOUN\tNN\t_\t3\tnsubj\t_\t_\n"
        "3\tchased\tchase\tVERB\tVBD\t_\t0\troot\t_\t_\n"
        "4\tcats\tcat\tNOUN\tNNS\t_\t3\tobj\t_\t_"
    )
    data = {
        "ud": sentence[0],
        "srl": {
            "token_index": 2,
            "sense": "chase.01",
            "labels": ["_", "ARG0", "V", "ARG1"],
        },
    }

    result = manager._preprocess("sample", data)

    assert result["gold_argument"] == [
        {"role": "ARG0", "span": "The dog"},
        {"role": "ARG1", "span": "cats"},
    ]
    assert result["gold_core_argument"] == [
        {"role": "ARG0", "span": "dog"},
        {"role": "ARG1", "span": "cats"},
    ]


def test_f1_counts_each_argument_at_most_once():
    evaluator = Evaluator()
    predict = [
        {"role": "ARG0", "span": "the dog"},
        {"role": "ARG0", "span": "dog"},
    ]
    gold = [{"role": "ARG0", "span": "dog"}]

    assert evaluator.strict_F1(predict, gold) == 2 / 3
    assert evaluator.relaxed_F1(predict, gold) == 2 / 3


def test_eval_uses_full_and_core_gold_arguments():
    evaluator = Evaluator()
    predict = [{"role": "ARG0", "span": "a dog"}]
    gold = {
        "gold_argument": [{"role": "ARG0", "span": "the dog"}],
        "gold_core_argument": [{"role": "ARG0", "span": "dog"}],
    }

    assert evaluator.eval(predict, gold) == {"strict F1": 0.0, "relaxed F1": 1.0}


def test_f1_is_zero_when_both_lists_are_empty():
    evaluator = Evaluator()

    assert evaluator.strict_F1([], []) == 0.0
    assert evaluator.relaxed_F1([], []) == 0.0