"""Paired LM and compositional training on the same weight tensors and token windows."""
from __future__ import annotations

import argparse
import json
import random
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from adhara_core import AdharaSRG, ByteBPETokenizer, SRGConfig
from adhara_core.contextual import pool_content
from adhara_core.trainer import sample_packed_batch
from scripts.bench_three_arm import _parquet_rows, _stream, _measure
from scripts.bench_implicit import ImplicitLink
from scripts.multi_rel import clear_slots, families, pack, supervision, sample_world
from scripts.writer_eval import utterances


def joint_config(vocab, paged):
    return SRGConfig.from_preset(
        "tiny", vocab_size=vocab, n_steps=2, n_attn_ops=1, n_delta_ops=1,
        top_k_seq_ops=2, delta_chunk_size=32, unit_rank=8 if paged else 16,
        init_pages=1, page_size=64, writable_slots=8, top_k_units=4, residual_ff_dim=64 if paged else 264,
        top_k_writable=0, span_width=4, role_rank=16, span_top_k=2 if paged else 0,
        contextual_routing=paged, write_context_gate=paged, write_gate_threshold=0.65,
        z_loss_weight=0,
    )


def corpus(args, train, held):
    atoms, comps = supervision(train, held)
    extra = [text for i, f in enumerate(train) for v in (0, 1, 2, 5, 6)
             for text in utterances(f, train[(i+3) % len(train)].value, v).values()]
    texts = [s for pair in atoms + comps for s in pair] + extra
    texts = texts * 5 + list(islice(_parquet_rows([args.train_parquet]), 200))
    tok = ByteBPETokenizer.train_from_texts(texts, vocab_size=1536, min_frequency=1, regex_version="v2")
    lengths = [len(tok.encode(v)) for f in train + held for v in (f.person, f.attribute, f.value)]
    if min(lengths) < 2 or max(lengths) >= 4:
        raise ValueError(("phrase widths", min(lengths), max(lengths)))
    stream = _stream(_parquet_rows([args.train_parquet]), tok, args.train_rows)
    return tok, stream


def support_weights(model, tok, pairs):
    """One differentiable CE step on each active rank direction of a temporary page."""
    device = model.tok_emb.weight.device
    ids, labels = pack(tok, pairs, device)
    out = model(ids, return_hidden=True, update_stats=False)
    row = torch.arange(len(ids), device=device)
    pos = (labels != -100).long().argmax(-1)
    addr = out["addresses"][row, pos, 0]
    cfg = model.config
    width = cfg.span_width
    target = F.pad(labels, (0, width), value=-100)[row[:, None], pos[:, None] + torch.arange(width, device=device)]
    # Negative CE gradient at a uniform prediction, with padding gradients zero.
    basis = F.normalize(model.tok_emb.weight, dim=-1)
    value = (basis[target.clamp_min(0)] - basis.mean(0)) * (target >= 0).unsqueeze(-1)
    rows = model.unit_pool.pages[0].span
    spare = rows.keys.size(0) * cfg.unit_rank - len(ids)
    if spare < cfg.writable_slots * cfg.unit_rank:
        raise ValueError("Insufficient locked allocation for this support batch")
    return {"unit_pool.pages.0.span.keys": F.pad(addr, (0, 0, 0, spare)).view_as(rows.keys),
            "unit_pool.pages.0.span.values": F.pad(value.flatten(1), (0, 0, 0, spare)).view_as(rows.values)}


def support_loss(model, out, weights, batch, positions, target):
    keys, values = weights.values()
    d = model.d_model
    keys = keys.flatten(0, 1)
    values = values.flatten(0, 1).view(len(keys), -1, d)
    basis = F.normalize(model.tok_emb.weight, dim=-1)
    probability = F.linear(out["addresses"][batch, positions, 0], F.normalize(keys, dim=-1))
    scores = [probability]
    # Accumulate a smooth two-step prediction in the same continuous coordinates.
    # No intermediate labels, answer matching or depth targets.
    mid = F.softmax(16 * probability.masked_fill(keys.norm(dim=1)==0, -torch.inf), 1) @ values.flatten(1)
    mid = mid.view(len(batch), -1, d)
    focus = model.contextual.focus(F.normalize(mid, dim=-1)*model.contextual.scale).softmax(1)
    source = F.normalize((F.normalize(mid, dim=-1)*focus).sum(1), dim=-1)
    content_width = model.config.span_dim - model.config.role_rank
    if content_width != d:
        source = F.normalize(pool_content(source, content_width), dim=-1)
    role = F.normalize(out["addresses"][batch, positions, 1, content_width:], dim=-1)
    address = F.normalize(torch.cat((source, 0.8 * role), -1), dim=-1)
    scores.append(F.linear(address, F.normalize(keys, dim=-1)))
    soft = (torch.stack(scores, 1)*16).masked_fill(keys.norm(dim=1)==0, -torch.inf).softmax(-1)
    depth = out["depth_weights"][batch, positions]
    pred = ((depth.unsqueeze(-1)*soft).sum(1) @ values.flatten(1)).view(len(batch), -1, d)
    logits = 12 * F.linear(F.normalize(pred, dim=-1), basis)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


def run_training(args, paged, train, held, tok, stream, device):
    torch.manual_seed(args.seed)
    cfg = joint_config(tok.vocab_size, paged)
    cfg.attention_decay = args.decay
    cfg.sequential_residual = args.sequential
    cfg.residual_shift = args.shift
    if args.arm == "backbone":
        # Secondary control only. Same non-span dimensions as the paged model.
        cfg.unit_rank, cfg.residual_ff_dim = 8, 64
    if args.balanced and paged:
        cfg.gated_context = True
        cfg.span_content_dim = 64
        cfg.residual_ff_dim = 152
        if args.shift or args.lexical:
            cfg.top_k_units = 2
            cfg.residual_ff_dim = 186
    model = AdharaSRG(cfg).to(device)
    clear_slots(model)
    if paged:
        with torch.no_grad():
            model.contextual.energy.bias.copy_(-1.5 * torch.arange(model.config.max_steps, device=device))
    groups = {}
    for name, param in model.named_parameters():
        rate = 0.002
        if args.balanced:
            if name == "contextual.mix":
                rate = 0.02
            elif not name.startswith("contextual."):
                rate = 0.0035 if name.startswith("tok_emb.") else 0.0045
        if args.lexical:
            if name.startswith("tok_emb."):
                rate = 0.006
            elif name.startswith("residual_core."):
                rate = 0.006
        groups.setdefault(rate, []).append(param)
    optimizer = torch.optim.AdamW([dict(params=p, lr=r) for r, p in groups.items()],
                                  betas=(0.9, 0.95 if args.decouple else 0.999), weight_decay=0.01)
    auxiliary = [p for n, p in model.named_parameters() if n.startswith(("contextual.", "tok_emb."))]
    rng = random.Random(args.seed)
    shuffle = random.Random(args.seed)
    atoms, _ = supervision(train, held)
    queries = [q for f in train for q in (
        (f.questions()["inference"], f.value),
        (ImplicitLink(**vars(f)).questions()["inference"], f.value),
        (f"{f.person} is assigned which {f.result} through their {f.relation}?", f.value),
    )]
    log = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        if step == args.steps // 2:
            for group in optimizer.param_groups:
                group["lr"] *= 0.45
        x, y = sample_packed_batch(stream, args.batch_size, args.seq_len, rng, device)
        lm_loss = model(x.long(), targets=y.long(), update_stats=False)["ce_loss"]
        lm_loss.backward()
        weights = {}
        if step < args.steps // 10:
            pairs = shuffle.sample(atoms, 48)
        else:
            support, examples = sample_world(train, [], queries, shuffle, step, args.steps)
            if paged:
                weights = support_weights(model, tok, support)
            pairs = examples + shuffle.sample(support, min(24, len(support)))
        inp, labels = pack(tok, pairs, device)
        out = torch.func.functional_call(
            model, weights, (inp,), dict(targets=labels, return_hidden=True, update_stats=False),
        )
        loss = out["ce_loss"]
        if paged:
            width = model.contextual.width
            positions = (labels != -100).long().argmax(-1)
            batch = torch.arange(len(inp), device=device)
            forecast = out["forecast"][batch, positions]
            target = F.pad(labels, (0, width), value=-100)[
                batch[:, None], positions[:, None] + torch.arange(width, device=device)]
            scores = F.linear(F.normalize(forecast, dim=-1), F.normalize(model.tok_emb.weight, dim=-1))
            loss = loss + F.cross_entropy(6 * scores.flatten(0, 1), target.flatten())
            if weights:
                # Smooth support likelihood supplies gradients for queries whose
                # correct unit is outside the selected sparse neighborhood.
                loss = loss + support_loss(model, out, weights, batch, positions, target)
        if args.decouple and step >= args.steps // 10:
            # Route the auxiliary gradient only to shared lexical features and
            # contextual addressing after the initial supervised warmup.
            (loss * 0.12).backward(inputs=auxiliary)
        else:
            (loss * (0.25 if args.balanced else 0.5)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0 or step + 1 == args.steps:
            log.append([step + 1, float(lm_loss.detach()), float(loss.detach())])
            print(args.seed, args.arm, *log[-1], flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    if paged:
        with torch.no_grad():
            params = dict(model.named_parameters())
            for name, tensor in support_weights(model, tok, [p for f in train + held for p in f.premises()]).items():
                params[name].copy_(tensor)
    clear_slots(model)
    return model, log


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-paged", action="store_true")
    parser.add_argument("--decouple", action="store_true")
    parser.add_argument("--lexical", action="store_true", help="Accelerate tied embeddings and shared FFN")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--decay", action="store_true")
    parser.add_argument("--balanced", action="store_true", help="Zero initial mixing, compact keys and grouped learning rates")
    parser.add_argument("--train-parquet", type=Path, default=Path("work/wiki/train-00000-of-00002.parquet"))
    parser.add_argument("--val-parquet", type=Path, default=Path("work/wiki/validation-00000-of-00001.parquet"))
    parser.add_argument("--train-rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("static", "paged", "backbone"), default="paged")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.train_parquet.samefile(args.val_parquet):
        raise ValueError("use separate training and validation splits")
    train, held = families(args.seed, 50)
    tok, data = corpus(args, train, held)
    paged = args.arm == "paged"
    model, log = run_training(args, paged, train, held, tok, data, torch.device(args.device))
    dest = args.out_dir
    model.save_checkpoint(dest, tok)
    meta = dict(seed=args.seed, lexical=args.lexical, decouple=args.decouple, balanced=args.balanced, arm=args.arm, losses=log, steps=args.steps, batch_size=args.batch_size,
                seq_len=args.seq_len, training_tokens=args.steps * args.batch_size * args.seq_len,
                train_rows=args.train_rows, config=model.config.to_dict(), torch=torch.__version__,
                device=str(model.tok_emb.weight.device), parameters=model.parameter_report(),
                activation=_measure(model, data[:args.seq_len].long()[None]))
    (dest.parent / (args.arm + "_train.json")).write_text(json.dumps(meta, indent=2))
    print(meta["activation"], flush=True)
    return 0
