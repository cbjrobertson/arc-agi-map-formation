"""Model-ID-generic version of cmlib/lm.py for Qwen3.5/3.8 hybrid (Gated DeltaNet + attention) models.

Convention (same as the stress test): activation row 0 = token embeddings, row l+1 = residual stream
after decoder block l. Only the requested rows and positions are kept, moved to CPU as float16.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from tokens import QWEN_GATHER_IDS


def load(model_id, revision=None, dtype=torch.bfloat16, device="cuda"):
    kw = dict(revision=revision, dtype=dtype, attn_implementation="sdpa")
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except (ValueError, KeyError):
        m = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    m.to(device).eval()
    return m


def parts(model):
    """(decoder_core, embed_tokens, layers, final_norm, lm_head) for causal-LM or multimodal wrappers."""
    core = model.model
    if hasattr(core, "language_model"):
        core = core.language_model
    return core, core.embed_tokens, core.layers, core.norm, model.lm_head


def n_rows(model):
    return len(parts(model)[2]) + 1


@torch.no_grad()
def run(model, ids, rows=None, keep=None, chunk=1024, gather=QWEN_GATHER_IDS, topk=0):
    """ids: 1-D LongTensor.
    rows: activation rows to keep (0 = embeddings, l+1 = after block l); None = all.
    keep: 1-D index array of positions to keep for activations; None = all.
    Returns dict: logp (T, len(gather)) full-vocab log-probs; acts {row: (len(keep), D) fp16 CPU};
    top (T, topk) ids of the most likely tokens if topk > 0."""
    core, emb, layers, norm, head = parts(model)
    dev = next(model.parameters()).device
    rows = set(range(len(layers) + 1)) if rows is None else set(rows)
    kidx = None if keep is None else torch.as_tensor(keep, device=dev)
    acts = {}

    def grab(row):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h = h[0]
            if kidx is not None:
                h = h.index_select(0, kidx)
            acts[row] = h.detach().to(torch.float16).cpu()
        return hook

    hooks = []
    if 0 in rows:
        hooks.append(emb.register_forward_hook(grab(0)))
    for l, layer in enumerate(layers):
        if l + 1 in rows:
            hooks.append(layer.register_forward_hook(grab(l + 1)))
    try:
        h = core(input_ids=ids.to(dev)[None], use_cache=False).last_hidden_state[0]
    finally:
        for hk in hooks:
            hk.remove()
    g = torch.tensor(gather, device=dev)
    outs, tops = [], []
    for s in range(0, h.shape[0], chunk):
        lg = head(h[s:s + chunk]).float()
        lse = torch.logsumexp(lg, -1, keepdim=True)
        outs.append((lg[:, g] - lse).cpu())
        if topk:
            tops.append(lg.topk(topk, -1).indices.cpu())
    out = {"logp": torch.cat(outs), "acts": acts}
    if topk:
        out["top"] = torch.cat(tops)
    return out
