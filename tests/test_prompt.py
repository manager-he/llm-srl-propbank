import pytest

from tools import (
    NO_FORMAT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    FrameAwareFewShotPrompt,
    NoFormatZeroShotPrompt,
    RandomFewShotPrompt,
    ZeroShotPrompt,
    format_examples,
)

EXAMPLES = [
    {
        "verb_marked_sentence": "The dog [[chased]] the cat .",
        "gold_argument": [{"role": "ARG0", "span": "The dog"}, {"role": "ARG1", "span": "the cat"}],
    },
    {
        "verb_marked_sentence": "Can we [[get]] some help ?",
        "gold_argument": [{"role": "ARGM-MOD", "span": "Can"}, {"role": "ARG0", "span": "we"}],
    },
]

SAMPLE = {
    "id": "test0",
    "verb_marked_sentence": "What if Google [[Morphed]] Into GoogleOS ?",
    "frame": "Predicate Frame (morph.01 - (cause to) change shape or transform):\n  - ARG1: thing changing",
    "gold_argument": [{"role": "ARG1", "span": "Google"}],
}


def test_format_examples():
    assert format_examples(EXAMPLES) == (
        "Example Sentence: The dog [[chased]] the cat .\n"
        "Example Arguments: ARG0 = The dog; ARG1 = the cat\n\n"
        "Example Sentence: Can we [[get]] some help ?\n"
        "Example Arguments: ARGM-MOD = Can; ARG0 = we"
    )


def test_format_examples_empty():
    assert format_examples([]) == ""


@pytest.mark.parametrize(
    "prompt",
    [ZeroShotPrompt(), RandomFewShotPrompt(EXAMPLES), FrameAwareFewShotPrompt(EXAMPLES)],
)
def test_messages_are_filled(prompt):
    system, user = prompt.get_messages(**SAMPLE)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["role"] == "user"
    assert SAMPLE["verb_marked_sentence"] in user["content"]
    assert "{" not in user["content"] and "<EXAMPLES>" not in user["content"]


def test_zero_shot_has_no_examples_or_frame():
    user = ZeroShotPrompt().get_messages(**SAMPLE)[1]["content"]
    assert user == "Sentence: " + SAMPLE["verb_marked_sentence"]


def test_random_few_shot_has_examples_but_no_frame():
    user = RandomFewShotPrompt(EXAMPLES).get_messages(**SAMPLE)[1]["content"]
    assert format_examples(EXAMPLES) in user
    assert SAMPLE["frame"] not in user


def test_frame_aware_adds_only_frame():
    random_user = RandomFewShotPrompt(EXAMPLES).get_messages(**SAMPLE)[1]["content"]
    frame_user = FrameAwareFewShotPrompt(EXAMPLES).get_messages(**SAMPLE)[1]["content"]
    assert frame_user == random_user + "\n" + SAMPLE["frame"]


def test_no_format_zero_shot_differs_from_zero_shot_only_in_label_format():
    system, user = NoFormatZeroShotPrompt().get_messages(**SAMPLE)
    assert system == {"role": "system", "content": NO_FORMAT_SYSTEM_PROMPT}
    assert user == ZeroShotPrompt().get_messages(**SAMPLE)[1]
    assert "PropBank" not in system["content"] and "ARG" not in system["content"]
    assert "JSON" in system["content"]  # required by response_format=json_object


def test_prompt_names_are_unique():
    prompts = [ZeroShotPrompt(), NoFormatZeroShotPrompt(), RandomFewShotPrompt([]), FrameAwareFewShotPrompt([])]
    assert len({p.prompt_name for p in prompts}) == 4


def test_template_keeps_phoenix_placeholders():
    # Phoenix fills {{variable}} itself, so the stored template must keep them
    assert "{{verb_marked_sentence}}" in FrameAwareFewShotPrompt(EXAMPLES).user_prompt_template
    assert "{{frame}}" in FrameAwareFewShotPrompt(EXAMPLES).user_prompt_template


def test_missing_variable_raises():
    with pytest.raises(KeyError):
        FrameAwareFewShotPrompt(EXAMPLES).get_messages(verb_marked_sentence="x")
