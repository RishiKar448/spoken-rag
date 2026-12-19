"""The browser demo re-implements search in JavaScript; both versions must rank passages the same way."""
import base64
import json
import shutil
import subprocess

import numpy as np
import pytest

from spokenrag import config, index

TEXTS = ["A tuple is immutable, so you cannot change it.", "Lists are mutable and lists can be aliased.",
         "Recursion needs a base case to stop.", "A dictionary maps keys to values.",
         "Bisection search halves the list each time.", "The list is sorted before the bisection search."]
QUERIES = ["can I change a tuple", "bisection search on lists", "base case", "quantum physics"]

SCRIPT = """
import { Index } from %s;
let input = "";
for await (const part of process.stdin) input += part;
const { data, queries, vectors } = JSON.parse(input);
const ix = new Index(data);
console.log(JSON.stringify(queries.map((q, i) => [ix.search(q, null), ix.search(q, vectors[i])])));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_and_python_search_rank_the_same(monkeypatch):
    rng = np.random.default_rng(0)
    ints = rng.integers(-127, 128, (len(TEXTS), 8)).astype(np.int8)
    query_vectors = rng.normal(size=(len(QUERIES), 8)).astype(np.float32)
    passages = [{"text": t, "slide": "", "sentences": []} for t in TEXTS]
    ix = index.Index(passages, ints.astype(np.float32))
    by_text = {index.QUERY_PREFIX + q: v for q, v in zip(QUERIES, query_vectors, strict=True)}
    monkeypatch.setattr(index, "embed", lambda texts: np.stack([by_text[t] for t in texts]))
    expected = [[ix.search(q, mode="bm25"), ix.search(q, mode="hybrid")] for q in QUERIES]

    data = {"passages": passages, "dim": 8, "vectors": base64.b64encode(ints.tobytes()).decode()}
    module = json.dumps((config.ROOT / "docs" / "demo" / "search.js").as_uri())
    out = subprocess.run(["node", "--input-type=module", "-e", SCRIPT % module], check=True, capture_output=True, text=True,
                         input=json.dumps({"data": data, "queries": QUERIES, "vectors": query_vectors.tolist()}))
    assert json.loads(out.stdout) == expected
