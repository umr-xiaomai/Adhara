"""Remove the intermediate relation from multi_rel_v3 questions and test transfer."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from adhara_core import AdharaSRG, OfflineUpdater
from adhara_core.device_utils import resolve_device
from scripts.bench_transfer import cold_read
from scripts.multi_rel import Link, clear_slots, edit_track, measure, pack, revisions, score_cold


class ImplicitLink(Link):
    def questions(self):
        prompts = super().questions()
        prompts["inference"] = f"{self.person} has which {self.result}?"
        prompts["paraphrase"] = f"{self.person} is assigned what {self.result}?"
        return prompts


def training_sets(train):
    """Use only training people, with one implicit wording and the original controls."""
    implicit, explicit, atoms = [], [], []
    for f in train:
        implicit.append((ImplicitLink(**vars(f)).questions()["inference"], f.value))
        explicit.append((f.questions()["inference"], f.value))
        atoms.extend(f.premises())
    return implicit, explicit, atoms


def adapt(model, tok, train, steps, seed):
    """Apply plain answer CE to the full language model. No routing or depth targets."""
    rng = random.Random(seed)
    implicit, explicit, atoms = training_sets(train)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0)
    losses = []
    model.train()
    for _ in range(steps):
        pairs = rng.sample(implicit, 24) + rng.sample(explicit, 12) + rng.sample(atoms, 12)
        ids, labels = pack(tok, pairs, model.tok_emb.weight.device)
        opt.zero_grad(set_to_none=True)
        loss = model(ids, targets=labels, update_stats=False)["ce_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    model.zero_grad(set_to_none=True)
    clear_slots(model)
    model.eval()
    return losses


def run(source, directory, steps, device_arg):
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if report["protocol"] != "multi_rel_v3" or not report["preconditioning"] or "A" not in report["tracks"]:
        raise ValueError("expected a preconditioned multi_rel_v3 track A run")
    seed, count = report["seed"], report["edits"]
    train = [Link(**row) for row in report["train"]]
    held = [Link(**row) for row in report["held"]]
    implicit = [ImplicitLink(**row) for row in report["held"]]
    prompts = [q for f in implicit for q in f.questions().values()]
    prompts.extend(f.questions()[k] for f in held for k in ("inference", "paraphrase"))
    _, plan = revisions(held, seed, count)
    if any(row["correction"] != [held[i].questions()["direct"], value]
           for row, (i, value) in zip(report["tracks"]["A"]["stream"], plan, strict=True)):
        raise ValueError("source edit order mismatch")
    directory.mkdir(parents=True, exist_ok=True)

    def compare(folder, changes, reference, baseline=None):
        raw = cold_read(folder, prompts, True)
        if not all(raw["replies"][q] == v for q, v in reference.items()):
            raise RuntimeError("source answers changed")
        data = score_cold(raw, implicit, changes, baseline or raw["replies"])
        return data

    initial = compare(source / "before", {}, report["before"]["answers"])
    versions = {i: [held[i].value, answer] for i, answer in plan}
    last = compare(source / "A" / "stream" / f"round-{count:03}", versions,
                   report["tracks"]["A"]["stream"][-1]["answers"], initial["answers"])
    result = dict(seed=seed, steps=steps, edits=count, original=dict(before=initial, after=last))
    if steps:
        device = resolve_device(device_arg)
        model, tok = AdharaSRG.load_checkpoint(source / "before", device=device)
        torch.manual_seed(seed)
        result["losses"] = adapt(model, tok, train, steps, seed)
        # Disabled writable rows make this a transfer-only checkpoint.
        model.online_write_trained = False
        model.save_checkpoint(directory / "before", tok)
        raw = cold_read(directory / "before", prompts, True)
        before = raw["replies"]
        result["before"] = score_cold(raw, implicit, {}, before)
        result["before"]["explicit"] = measure(held, {}, before, before)
        print(seed, "before", result["before"]["metrics"]["inference"], flush=True)
        precision = OfflineUpdater.estimate_span_precision(
            model, (tok.encode_chat_turn(q) for f in train + held for q, _ in f.premises()),
        )
        result["stream"] = edit_track(model, tok, implicit, "A", plan, before, directory / "stream",
                                      cold_read, report["edit_steps"], precision=precision)
        requested = {}
        for row, (i, value) in zip(result["stream"], plan, strict=True):
            requested[i] = [held[i].value, value]
            row["explicit"] = measure(held, requested, before, row["answers"])
    (directory / "implicit.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--adapt-steps", type=int, default=0)
    args = parser.parse_args()
    if args.adapt_steps < 0 or args.source.resolve() == args.out_dir.resolve():
        parser.error("nonnegative adaptation steps and a separate output directory required")
    torch.set_num_threads(1)
    run(args.source, args.out_dir, args.adapt_steps, args.device)
