"""Downloads questions from HotpotQA (Yang et al., 2018, CC BY-SA 4.0).

Every question needs facts from two Wikipedia paragraphs. The paragraphs of all
questions in a split, including the distractors, are pooled into one corpus.

dev  - used while building and tuning the retriever
test - different questions, only used for the reported numbers"""
import json
import urllib.request
from pathlib import Path

CACHE = Path(__file__).parent / "data"
URL = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
       "&config=distractor&split=validation&offset={offset}&length=100")
SPLITS = {"dev": [0], "test": [2000, 4000, 6000]}  # offsets, 100 questions each


def load(split: str) -> list[dict]:
    path = CACHE / f"{split}.json"
    if not path.exists():
        rows = []
        for offset in SPLITS[split]:
            with urllib.request.urlopen(URL.format(offset=offset), timeout=60) as response:
                rows += [r["row"] for r in json.load(response)["rows"]]
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def paragraphs(rows: list[dict]) -> dict[str, str]:
    """title -> text for the pooled corpus."""
    return {
        title: "".join(sentences).strip()
        for row in rows
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"])
    }
