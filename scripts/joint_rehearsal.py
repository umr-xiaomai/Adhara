"""Rehearse the training split with the deployed span weights present."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from adhara_core.trainer import sample_packed_batch
from scripts.bench_implicit import ImplicitLink
from scripts.bench_three_arm import _parquet_rows, _stream
from scripts.joint_training import support_weights
from scripts.multi_rel import families, pack, clear_slots
from scripts.transfer_eval import clean_load


def rehearse(args):
    torch.manual_seed(args.seed)
    model, tok = clean_load(args.checkpoint, args.device)
    paged = bool(model.config.span_top_k)
    rng = random.Random(args.seed + 2000)
    shuffle = random.Random(args.seed + 3000)
    train, held = families(args.seed, 50)
    data = _stream(_parquet_rows([args.train_parquet]), tok, args.train_rows)
    samples = [p for link in train for p in (
        *link.premises(), (link.questions()["inference"], link.value),
        (ImplicitLink(**vars(link)).questions()["inference"], link.value))]
    # Keep the deployed page fixed between support refits. Only the training
    # population supplies language rehearsal queries and compound supervision.
    common = []
    gates = []
    for name, weight in model.named_parameters():
        if ".span." in name or name.startswith("write_head."):
            weight.requires_grad_(False)
        elif name.startswith("contextual.strength."):
            gates.append(weight)
        else:
            common.append(weight)
    opt = torch.optim.AdamW([dict(params=common, lr=0.00085), dict(params=gates, lr=0.01)], weight_decay=0.01)
    if args.anneal:
        opt.param_groups[0]["lr"] = 0.0018
    log = []
    for step in range(args.steps):
        if args.anneal:
            opt.param_groups[0]["lr"] = 0.00015 + 0.00165 * (1.0 - step / args.steps)
        elif step == args.steps * 2 // 3:
            for group in opt.param_groups:
                group["lr"] *= 0.4
        opt.zero_grad(set_to_none=True)
        x, y = sample_packed_batch(data, 8, 128, rng, args.device)
        lm = model(x.long(), targets=y.long(), update_stats=False)["ce_loss"]
        lm.backward()
        x, y = pack(tok, shuffle.sample(samples, 48), args.device)
        ce = model(x, targets=y, update_stats=False)["ce_loss"]
        if args.isolate_lexicon:
            if paged:
                (ce * 0.1).backward(inputs=list(model.contextual.parameters()))
        elif args.decouple:
            (ce * 0.1).backward(inputs=[p for n, p in model.named_parameters()
                                      if n.startswith(("contextual.", "tok_emb."))])
        else:
            (ce * (0.1 if args.anneal else 0.4)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if paged and ((step + 1) % 32 == 0 or step + 1 == args.steps):
            with torch.no_grad():
                params = dict(model.named_parameters())
                atoms = [p for f in train + held for p in f.premises()]
                for name, tensor in support_weights(model, tok, atoms).items():
                    params[name].copy_(tensor)
        log.append([step + 1, float(lm.detach()), float(ce.detach())])
        if step % 20 == 0 or step + 1 == args.steps:
            print(args.seed, *log[-1], flush=True)
    clear_slots(model)
    model.save_checkpoint(args.destination, tok)
    arm = "paged" if paged else ("backbone" if model.config.unit_rank == 8 else "static")
    meta = dict(seed=args.seed, arm=arm, decouple=args.decouple, isolate_lexicon=args.isolate_lexicon,
                anneal=args.anneal, train_rows=args.train_rows, losses=log, training_tokens=1024 * args.steps)
    args.output.write_text(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-parquet", type=Path, default=Path("work/wiki/train-00000-of-00002.parquet"))
    parser.add_argument("--train-rows", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=192)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--decouple", action="store_true")
    options.add_argument("--isolate-lexicon", action="store_true",
                         help="Only the contextual branch receives the rehearsal auxiliary gradient")
    parser.add_argument("--anneal", action="store_true")
    rehearse(parser.parse_args())
