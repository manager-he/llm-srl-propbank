from config import DATADIR, FRAMEDIR
from conllu import parse

import os
import xml.etree.ElementTree as ET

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
            token_lines = [
                line.split("\t")
                for line in block.splitlines()
                if line and not line.startswith("#") and line.split("\t")[0].isdigit()
            ]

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
            lines.append(f"  - ARG{role.attrib.get('n')}: {role.attrib.get('descr')}")
        return "\n".join(lines)