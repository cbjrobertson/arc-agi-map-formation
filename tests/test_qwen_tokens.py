"""1:1 symbol-to-token mapping and alignment for the Qwen tokenisers (mirrors test_core.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tokens import patch_cmlib, QWEN_ALPHABETS, QWEN_BOS_ID, QWEN_SEP_ID, QWEN_GATHER_IDS  # noqa: E402
from cmlib import hmm as H, common, lm  # noqa: E402

MODELS = ["Qwen/Qwen3.5-27B", "Qwen/Qwen3.8-27B"]


@pytest.fixture(autouse=True, scope="module")
def _qwen_ids():
    """Patch cmlib to the Qwen IDs for this module only, so test_core.py keeps its OLMo IDs."""
    saved = (dict(H.ALPHABETS), H.BOS_ID, H.SEP_ID, list(lm.GATHER_IDS), list(common.GATHER_IDS))
    patch_cmlib()
    yield
    H.ALPHABETS, H.BOS_ID, H.SEP_ID, lm.GATHER_IDS, common.GATHER_IDS = saved
STR = {("A", 3): " F Q V", ("A", 2): " F Q", ("B", 3): " K M Z", ("B", 2): " K M"}


@pytest.fixture(scope="module", params=MODELS)
def tok(request):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(request.param)


@pytest.mark.parametrize("key", list(QWEN_ALPHABETS))
def test_one_to_one(tok, key):
    letters = STR[key].split()
    rng = np.random.default_rng(0)
    xs = rng.integers(0, len(letters), 500)
    s = "".join(" " + letters[i] for i in xs)
    enc = tok(s, add_special_tokens=False).input_ids
    assert enc == [QWEN_ALPHABETS[key][i] for i in xs]


def test_specials(tok):
    assert tok.convert_ids_to_tokens(QWEN_BOS_ID) == "<|endoftext|>"
    assert tok("\n\n", add_special_tokens=False).input_ids == [QWEN_SEP_ID]
    assert tok("x", add_special_tokens=True).input_ids == tok("x", add_special_tokens=False).input_ids  # no auto BOS


def test_patch_and_alignment():
    assert common.alpha_cols("A", 3) == [0, 1, 2] and common.alpha_cols("B", 2) == [3, 4]
    xs = H.wing().sample(300, np.random.default_rng(1))
    inp = common.make_input(xs, "A", 2).numpy()
    assert inp[0] == QWEN_BOS_ID and len(inp) == len(xs)
    for t in range(1, len(xs)):
        assert inp[t] == QWEN_ALPHABETS[("A", 2)][xs[t - 1]]
    assert QWEN_GATHER_IDS[:3] == QWEN_ALPHABETS[("A", 3)]
