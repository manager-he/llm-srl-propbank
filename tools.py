from config import DATADIR, FRAMEDIR
from conllu import parse
from phoenix.client import Client
from phoenix.client.types import PromptVersion

import os
import random
import re
import xml.etree.ElementTree as ET
from typing import List

class DataManager:
    def __init__(self) -> None:
        # Keyed by roleset id, not file name (e.g. like.01 lives in liken.xml)
        self.rolesets = self._index_rolesets()

    @staticmethod
    def _index_rolesets():
        index = {}
        for filename in os.listdir(FRAMEDIR):
            if filename.endswith(".xml"):
                tree = ET.parse(os.path.join(FRAMEDIR, filename))
                for roleset in tree.iter("roleset"):
                    index[roleset.attrib["id"]] = roleset
        return index



    def build_dataset(self, path: str):
        with open(path, encoding="utf-8") as f:
            raw_blocks = f.read().strip().split("\n\n")

        dataset = []
        for block in raw_blocks:
            # Let `conllu` handle comments, MWT filtering, and standard 10 UD fields
            sent = parse(block)[0]
            token_lines = [line.split("\t") for line in block.splitlines() if line.split("\t")[0].isdigit()]

            # Pair each predicate with its arg column (11 + p_idx) before filtering so columns stay aligned
            pred_rows = [
                (i, cols[10])
                for i, cols in enumerate(token_lines)
                if len(cols) > 10 and cols[10] != "_"
            ]

            srl = []
            for p_idx, (tok_idx, sense) in enumerate(pred_rows):
                labels = [
                    cols[11 + p_idx] if len(cols) > 11 + p_idx else "_"
                    for cols in token_lines
                ]
                if token_lines[tok_idx][3] != "VERB" or sense == "be.03":
                    continue
                if sense.endswith(".LV") or sense not in self.rolesets:
                    continue
                if all(label == "_" for label in labels):
                    continue
                srl.append({"token_index": tok_idx, "sense": sense, "labels": labels})

            dataset.append({"ud": sent, "srl": srl})
        return dataset

    def get_roleset_text(self, roleset_id):
        # Light-verb senses in Universal PropBank (e.g. have.LV) have no PropBank frame
        if roleset_id.endswith(".LV"):
            return f"Predicate Frame ({roleset_id}): light verb, no PropBank frame"
        roleset = self.rolesets.get(roleset_id)
        if roleset is None:
            raise KeyError(f"Roleset {roleset_id} not found in {FRAMEDIR}")
        name = roleset.attrib.get("name", "")
        lines = [f"Predicate Frame ({roleset_id} - {name}):"]
        for role in roleset.findall("./roles/role"):
            n = role.attrib.get("n", "")
            # A few frames list a modifier as n="m" with its function tag in f, e.g. rise.01 ARGM-LOC "medium"
            label = f"ARGM-{role.attrib.get('f', '').upper()}" if n.lower() == "m" else f"ARG{n}"
            lines.append(f"  - {label}: {role.attrib.get('descr')}")
        return "\n".join(lines)

    @staticmethod
    def _subtree(root, children):
        nodes = [root]
        for node in nodes:
            nodes.extend(children.get(node, []))
        return nodes

    def _preprocess(self, id, data) -> dict:
        """Convert a single target ({"ud": sentence, "srl": predicate}) into a benchmark record"""
        words = [tok for tok in data["ud"] if isinstance(tok["id"], int)]
        forms = {tok["id"]: tok["form"] for tok in words}
        children = {}
        for tok in words:
            children.setdefault(tok["head"], []).append(tok["id"])

        gold_argument = []
        gold_core_argument = []
        span_lengths = []
        for word, label in zip(words, data["srl"]["labels"]):
            if label not in ("_", "V"):
                # UP tags only the head word, so the span is the head plus all its dependents
                span = sorted(self._subtree(word["id"], children))
                gold_argument.append({"role": label, "span": " ".join(forms[i] for i in span)})
                gold_core_argument.append({"role": label, "span": word["form"]})
                span_lengths.append(len(span))

        pred = words[data["srl"]["token_index"]]
        verb_marked_sentence = " ".join(
            f"[[{tok['form']}]]" if tok["id"] == pred["id"] else tok["form"] for tok in words
        )
        return {
            "id": id,
            # Flat slicing fields for filtering / grouping (Phoenix example metadata, pandas groupby)
            "metadata": {
                "sample_id": id,
                "split": data.get("split"),
                "sent_id": data["ud"].metadata.get("sent_id"),
                "sense": data["srl"]["sense"],
                "lemma": pred["lemma"],
                "sentence_length": len(words),
                "num_arguments": len(gold_argument),
                "gold_roles": sorted({arg["role"] for arg in gold_argument}),
                "max_argument_length": max(span_lengths, default=0),
            },
            "verb_marked_sentence": verb_marked_sentence,
            "frame": self.get_roleset_text(data["srl"]["sense"]),
            "gold_argument": gold_argument,
            "gold_core_argument": gold_core_argument,
        }

    @staticmethod
    def _arg_contains_predicate(target) -> bool:
        """True if an argument head is an ancestor of the predicate, so its subtree span would include the predicate."""
        words = [tok for tok in target["ud"] if isinstance(tok["id"], int)]
        head = {tok["id"]: tok["head"] for tok in words}
        arg_ids = {tok["id"] for tok, label in zip(words, target["srl"]["labels"]) if label not in ("_", "V")}
        node = words[target["srl"]["token_index"]]["id"]
        while node := head.get(node):  # walk up to the root (head 0)
            if node in arg_ids:
                return True
        return False

    def aggregate_dataset(self, dataset, mark, sample_size=None, seed=0) -> List:
        """mark: train, test, dev. Skips propositions whose gold span would contain the predicate,
        then randomly samples `sample_size` of them (all if None). Ids keep the index in the full split."""
        targets = [
            {"ud": data["ud"], "srl": srl, "split": mark}
            for data in dataset
            for srl in data["srl"]
        ]
        targets = [(i, t) for i, t in enumerate(targets) if not self._arg_contains_predicate(t)]
        if sample_size:
            targets = random.Random(seed).sample(targets, min(sample_size, len(targets)))
        return [self._preprocess(mark + str(i), t) for i, t in targets]


class PromptBase:
    def __init__(self):
        # prompt should use {{variable_name}} for placeholders
        self.prompt_name = "prompt base"
        self.sys_prompt_template = None
        self.user_prompt_template = None

    def show(self):
        print(f"Prompt Name: {self.prompt_name}")
        print(f"System Prompt Template: {self.sys_prompt_template}")
        print(f"User Prompt Template: {self.user_prompt_template}")

    def fill(self, prompt, **kwargs):
        # Fill only {{name}} placeholders (Phoenix mustache style), so literal JSON braces in examples survive
        return re.sub(r"\{\{(\w+)\}\}", lambda m: str(kwargs[m.group(1)]), prompt) if prompt else None

    def get_messages(self, **kwargs):
        sys_prompt = self.fill(self.sys_prompt_template, **kwargs)
        user_prompt = self.fill(self.user_prompt_template, **kwargs)
        messages = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        return messages

    def upload_prompt(self, client: Client):
        raw_messages = ([{"role": "system", "content": self.sys_prompt_template}] if self.sys_prompt_template else []) + ([{"role": "user", "content": self.user_prompt_template}] if self.user_prompt_template else [])
        
        prompt = client.prompts.create(
                name=self.prompt_name,
                version=PromptVersion(
                    raw_messages,
                    model_name="gpt-5-nano",
                )
            )
        print(f"Uploaded prompt: {self.prompt_name}")
        return prompt

    def get_prompt_from_client(self, client: Client):
        # how to use: openai.chat.completion(**prompt.format(variables=input))
        return client.prompts.get(prompt_identifier=self.prompt_name)


SYSTEM_PROMPT = """You are a semantic role labeling system using PropBank roles.
The target predicate in the sentence is marked as [[verb]].
Find its arguments and label each with a PropBank role (ARG0-ARG5, ARGM-*, R-*, C-*).
Copy each span exactly from the sentence. Do not include the predicate.
Return JSON with one key "arguments": a list of objects with "role" and "span"."""

# Same as SYSTEM_PROMPT minus every mention of PropBank and its label set, to see what roles the LLM picks on its own
NO_FORMAT_SYSTEM_PROMPT = """You are a semantic role labeling system.
The target predicate in the sentence is marked as [[verb]].
Find its arguments and label each with a semantic role.
Copy each span exactly from the sentence. Do not include the predicate.
Return JSON with one key "arguments": a list of objects with "role" and "span"."""

def format_examples(datapoints):
    """Turn dataset records into few-shot example text."""
    return "\n\n".join(
        f"Example Sentence: {d['verb_marked_sentence']}\nExample Arguments: "
        + "; ".join(f"{a['role']} = {a['span']}" for a in d["gold_argument"])
        for d in datapoints
    )

def json_format_exmaples(datapoints):
    """Turn dataset records into few-shot example text in JSON format."""
    import json
    return "\n\n".join(
        f"Example Sentence: {d['verb_marked_sentence']}\nExample Output: "
        + json.dumps({"arguments": d["gold_argument"]})  # same shape the model must return
        for d in datapoints
    )


class ZeroShotPrompt(PromptBase):
    def __init__(self):
        super().__init__()
        self.prompt_name = "srl-zero-shot"
        self.sys_prompt_template = SYSTEM_PROMPT
        self.user_prompt_template = """Sentence: {{verb_marked_sentence}}"""


class NoFormatZeroShotPrompt(PromptBase):
    """Zero-shot without frame, examples, or any PropBank label format."""
    def __init__(self):
        super().__init__()
        self.prompt_name = "srl-zero-shot-no-format"
        self.sys_prompt_template = NO_FORMAT_SYSTEM_PROMPT
        self.user_prompt_template = """Sentence: {{verb_marked_sentence}}"""


class RandomFewShotPrompt(PromptBase):
    def __init__(self, examples):
        super().__init__()
        self.prompt_name = "srl-random-few-shot"
        self.sys_prompt_template = SYSTEM_PROMPT
        self.user_prompt_template = """Examples:
<EXAMPLES>

Sentence to label: {{verb_marked_sentence}}""".replace("<EXAMPLES>", json_format_exmaples(examples))


class FrameAwareFewShotPrompt(PromptBase):
    def __init__(self, examples):
        super().__init__()
        self.prompt_name = "srl-frame-aware-few-shot"
        self.sys_prompt_template = SYSTEM_PROMPT
        self.user_prompt_template = """Examples:
<EXAMPLES>

Frame: role definitions for this predicate, not text to copy.
Label a listed role only if the sentence expresses it; ARGM-* modifiers may be added even if not listed.
{{frame}}

Sentence to label: {{verb_marked_sentence}}""".replace("<EXAMPLES>", json_format_exmaples(examples))


