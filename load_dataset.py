import os
from pathlib import Path
from huggingface_hub import hf_hub_download

from config import DATADIR

repo_id = "dannashao/UniversalPropBank_ENG"
splits = [
    "en_ewt-up-train.conllu",
    "en_ewt-up-dev.conllu",
    "en_ewt-up-test.conllu",
]

for filename in splits:
    if os.path.isfile(Path(DATADIR) / filename):
        print(f"{filename} already exists")
        continue
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=DATADIR,
    )
    print(f"Downloaded: {path}")