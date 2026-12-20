"""Cold, read-only generation. Its only inputs are a portable checkpoint and prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from adhara_core.config import EOS_ID
from adhara_core.model import AdharaSRG


@torch.no_grad()
def decode(model, tok, prompts, trace=False, max_tokens=10, *, ablate_feedback=False,
           ablate_transitions=False, capture_depth=False):
    """Group equal-length prompts for exact greedy decoding without padding."""
    groups = {}
    if trace:
        locked = torch.cat([page.active_mask & ~page.writable_mask for page in model.unit_pool.pages]).cpu()
    for q in prompts:
        ids = tok.encode_chat_turn(q)
        groups.setdefault(len(ids), []).append((q, ids))
    replies, routes, addresses = {}, {}, {}
    for group in groups.values():
        for start in range(0, len(group), 32):
            batch = group[start:start + 32]
            x = torch.tensor([ids for _, ids in batch])
            generated = [[] for _ in batch]
            done = set()
            cache = None
            for t in range(max_tokens):
                capture = trace and t == 0
                observe = capture_depth and t == 0
                out = model(x, update_stats=False, use_cache=True, kv_cache=cache,
                            record_trace=capture, return_hidden=capture or observe,
                            ablate_feedback=ablate_feedback, ablate_transitions=ablate_transitions)
                cache = out["kv_cache"]
                if observe:
                    # Diagnostic readout only. Never feed decoded tokens to a later step.
                    representation = out["span_steps"][:, -1]
                    basis = torch.nn.functional.normalize(model.tok_emb.weight.float(), dim=-1)
                    ids = (torch.nn.functional.normalize(representation.float(), dim=-1) @ basis.T).argmax(-1)
                    for i, (q, _) in enumerate(batch):
                        addresses[q] = out["addresses"][i, -1].float().clone()
                        routes[q] = {
                            "depth": out["depth_weights"][i, -1].tolist(),
                            "spans": [tok.decode(row[:row.index(EOS_ID)] if EOS_ID in row else row)
                                      for row in ids[i].tolist()],
                        }
                if capture:
                    tr = out["trace"]
                    for i, (q, _) in enumerate(batch):
                        units = tr["unit_tensor"][:, i, -1]
                        routes[q] = {
                            "states": tr["route_tensor"][:, i, -1].tolist(),
                            "units": units.tolist(),
                            "locked": locked[units].tolist(),
                        }
                        if "emissions" in out:
                            states = out["emissions"][i, -1].float()
                            basis = torch.nn.functional.normalize(model.tok_emb.weight.float(), dim=-1)
                            ids = (states @ basis.T).argmax(-1).tolist()
                            routes[q]["emitted"] = [tok.decode([v]) for v in ids]
                            routes[q]["weights"] = out["depth_weights"][i, -1].tolist()
                x = out["logits"][:, -1].argmax(-1, keepdim=True)
                for i, token in enumerate(x.flatten().tolist()):
                    if token == EOS_ID:
                        done.add(i)
                    if i not in done:
                        generated[i].append(token)
                if len(done) == len(batch):
                    break
            replies.update({q: tok.decode(ids) for (q, _), ids in zip(batch, generated)})
    result = {"replies": replies, "routes": routes}
    if addresses:
        result["address_order"] = list(prompts)
        stacked = torch.stack([addresses[q] for q in prompts])
        result["address_similarity"] = (stacked[:, 0] @ stacked[:, -1].T).tolist()
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    prompts = json.load(sys.stdin)
    model, tok = AdharaSRG.load_checkpoint(Path.cwd())
    model.eval()
    for page in model.unit_pool.pages:
        for weight in (page.k_in, page.U, page.G, page.V, page.E):
            if weight[page.writable_mask].count_nonzero():
                raise RuntimeError("unmuted writable row in blind evaluation")
    trace = "--trace" in sys.argv
    if model.contextual is not None:
        result = decode(model, tok, prompts, capture_depth=trace)
        if trace:
            for name in ("ablate_feedback", "ablate_transitions"):
                result[name] = decode(model, tok, prompts, **{name: True})["replies"]
        print(json.dumps(result, allow_nan=False))
        return
    result = decode(model, tok, prompts, trace)
    if trace:
        if model.aligned is not None:
            result["zero_feedback"] = decode(model, tok, prompts, ablate_feedback=True)["replies"]
        # Leave sequence transitions active to isolate the contribution of E_i.
        for page in model.unit_pool.pages:
            page.E.zero_()
        result["zero_E"] = decode(model, tok, prompts, True)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
