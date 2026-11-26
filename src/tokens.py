"""Qwen token IDs for the HMM alphabets, and a runtime patch of cmlib's OLMo-specific constants.

Derived 2026-11-25 from the tokenisers of Qwen/Qwen3.5-9B, Qwen3.5-27B and Qwen3.8-27B (identical).
Qwen defines no BOS token; we use <|endoftext|> (248044) as the start token, mirroring the
stress test's use of OLMo's <|endoftext|>.
"""
import os
import sys

DERISK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repo root, which holds cmlib/
if DERISK not in sys.path:
    sys.path.insert(0, DERISK)

QWEN_ALPHABETS = {
    ("A", 3): [426, 1167, 629],   # " F", " Q", " V"
    ("A", 2): [426, 1167],        # " F", " Q"
    ("B", 3): [710, 380, 1799],   # " K", " M", " Z"
    ("B", 2): [710, 380],         # " K", " M"
}
QWEN_BOS_ID = 248044              # <|endoftext|>
QWEN_SEP_ID = 271                 # "\n\n"
QWEN_GATHER_IDS = [426, 1167, 629, 710, 380, 1799]  # F Q V K M Z


def patch_cmlib():
    """Point cmlib's module-level token constants at the Qwen IDs. Returns (H, common)."""
    from cmlib import hmm as H, common, lm
    H.ALPHABETS = dict(QWEN_ALPHABETS)
    H.BOS_ID = QWEN_BOS_ID
    H.SEP_ID = QWEN_SEP_ID
    lm.GATHER_IDS = list(QWEN_GATHER_IDS)
    common.GATHER_IDS = list(QWEN_GATHER_IDS)  # imported by name into common
    return H, common
