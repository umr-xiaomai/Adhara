"""Training-only marginalization over latent span paths, without routing labels."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from adhara_core import AdharaSRG
from adhara_core.contextual import pool_content
from scripts.bench_implicit import ImplicitLink
from scripts.joint_training import support_weights
from scripts.multi_rel import families, pack, sample_world, clear_slots


def path_loss(model, weights, out, labels):
    """Marginal token likelihood on temporary support weights.

    The first posterior is over projections, the second over all paths
    from those projections. Neither the intermediate target nor a path
    length is supplied. Only training batches use this relaxation.
    """
    d, w = model.d_model, model.config.span_width
    keys, values = weights.values()
    keys = keys.flatten(0, 1)
    active = keys.norm(dim=-1) > 0
    keys = F.normalize(keys[active], dim=-1)
    values = values.flatten(0, 1)[active].view(-1, w, d)
    row = torch.arange(len(labels), device=labels.device)
    pos = (labels != -100).long().argmax(-1)
    target = F.pad(labels, (0, w), value=-100)[row[:, None], pos[:, None] + torch.arange(w, device=labels.device)]
    addr = out["addresses"][row, pos]
    depth = out["depth_weights"][row, pos].clamp_min(1e-8)
    first = F.log_softmax(18 * (addr[:, 0] @ keys.T), dim=-1)

    normalized = F.normalize(values, dim=-1)
    focus = model.contextual.focus(normalized * model.contextual.scale).softmax(1)
    source = F.normalize((normalized * focus).sum(1), dim=-1)
    content_width = model.config.span_dim - model.config.role_rank
    if content_width != d:
        source = F.normalize(pool_content(source, content_width), dim=-1)
    role = F.normalize(addr[:, 1, content_width:], dim=-1)
    content_score = source @ keys[:, :content_width].T
    role_score = role @ keys[:, content_width:].T
    next_score = (content_score[None] + 0.8 * role_score[:, None]) / (1.64 ** 0.5)
    second = torch.logsumexp(first[:, :, None] + F.log_softmax(18 * next_score, dim=-1), 1)
    prior = torch.logsumexp(torch.stack((first, second), 1) + depth.log()[..., None], 1)

    basis = F.normalize(model.tok_emb.weight, dim=-1)
    scores = 12 * F.linear(normalized, basis)
    logprobs = F.log_softmax(scores.float(), dim=-1)
    positions = torch.arange(w, device=target.device)
    likelihood = logprobs[:, positions, target.clamp_min(0)].transpose(0, 1)
    likelihood = (likelihood * (target != -100)[:, None]).sum(-1)
    return -torch.logsumexp(prior + likelihood, 1).mean()


def refine(folder, destination, seed, device, steps=160, address_only=False):
    model, tok = AdharaSRG.load_checkpoint(folder, device=device)
    train, held = families(seed, 50)
    queries = [q for f in train for q in (
        (f.questions()["inference"], f.value),
        (ImplicitLink(**vars(f)).questions()["inference"], f.value),
        (f"{f.person} is assigned which {f.result} through their {f.relation}?", f.value),
    )]
    rng = random.Random(seed + 1000)
    # Use randomized support built only from training entities. Tune the
    # continuous address encoder without perturbing the language backbone.
    params = [p for name, p in model.contextual.named_parameters()
              if not address_only or name.split(".")[0] in {"cue", "role", "focus", "energy"}]
    opt = torch.optim.AdamW(params, lr=0.0018, weight_decay=0)
    model.eval()
    log = []
    for step in range(steps):
        support, examples = sample_world(train, [], queries, rng, step, steps)
        examples.extend(rng.sample(support, 20))
        inputs, labels = pack(tok, examples, device)
        weights = support_weights(model, tok, support)
        out = torch.func.functional_call(model, weights, (inputs,),
                                         dict(targets=labels, return_hidden=True, update_stats=False))
        ce = out["ce_loss"]
        marginal = path_loss(model, weights, out, labels)
        loss = marginal + 0.25 * ce
        opt.zero_grad(set_to_none=True)
        loss.backward(inputs=params)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        log.append([step+1, float(ce.detach()), float(marginal.detach())])
        if step % 20 == 0 or step + 1 == steps:
            print(seed, *log[-1], flush=True)
    with torch.no_grad():
        params = dict(model.named_parameters())
        for name, tensor in support_weights(model, tok, [p for f in train + held for p in f.premises()]).items():
            params[name].copy_(tensor)
    clear_slots(model)
    model.save_checkpoint(destination, tok)
    (destination.parent / "refine.json").write_text(json.dumps(dict(seed=seed, losses=log)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--address-only", action="store_true")
    args = parser.parse_args()
    refine(args.folder, args.destination, args.seed, args.device, args.steps, args.address_only)
