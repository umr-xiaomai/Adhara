"""Intervene on the continuous feedback of a cold multi_rel_v3 checkpoint."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from adhara_core import AdharaSRG
from scripts.transfer_eval import decode


@torch.no_grad()
def intervene(model, tok, pairs):
    """Change only the second read's content, keeping its cue and residual stream intact."""
    if model.contextual is None or model.config.n_steps != 2:
        raise ValueError("expected a two-read contextual checkpoint")
    groups = {}
    for target, donor in pairs:
        groups.setdefault(len(tok.encode_chat_turn(target)), []).append((target, donor))
    step = model.contextual.step
    swapped = {}
    for group in groups.values():
        for offset in range(0, len(group), 32):
            batch = group[offset:offset + 32]
            ids = [torch.tensor(tok.encode_chat_turn(q)) for _, q in batch]
            x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
            hidden = model(x, return_hidden=True, update_stats=False)
            positions = torch.tensor([len(row) - 1 for row in ids])
            spans = hidden["span_steps"][torch.arange(len(batch)), positions, 0]

            def replace(tokens, residual, route, docs, index, history, feedback):
                if index == 1 and history is None:
                    feedback = feedback.clone()
                    feedback[:, -1] = spans
                return step(tokens, residual, route, docs, index, history, feedback)

            # A single equal-length prefill in decode preserves the row order.
            with patch.object(model.contextual, "step", replace):
                prompts = [q for q, _ in batch]
                swapped.update(decode(model, tok, prompts)["replies"])
    return swapped


@torch.no_grad()
def child():
    torch.set_num_threads(1)
    pairs = json.load(sys.stdin)
    model, tok = AdharaSRG.load_checkpoint(Path.cwd())
    model.eval()
    prompts = [q for q, _ in pairs]
    forward = model.sequence_ops.forward_step

    def muted(*args, **kwargs):
        dx, dr, *outputs = forward(*args, **kwargs)
        return torch.zeros_like(dx), torch.zeros_like(dr), *outputs

    replies = decode(model, tok, prompts)["replies"]
    with patch.object(model.sequence_ops, "forward_step", muted):
        no_sequence = decode(model, tok, prompts)["replies"]
    print(json.dumps(dict(original=replies, swapped=intervene(model, tok, pairs), no_sequence=no_sequence)))


def probe(source, track, number):
    from scripts.multi_rel import Link, rate

    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    held = [Link(**row) for row in report["held"]]
    rows = report["tracks"][track]["stream"]
    if not 0 <= number <= len(rows):
        raise ValueError("round outside this stream")
    checkpoint = source / track / "stream" / f"round-{number:03}" if number else source / "before"
    record = rows[number - 1] if number else report["before"]
    current = {r["index"]: r["correction"][1] for r in rows[:number]}
    expected, pairs, kinds = {}, [], {}
    # Rotate by one person within relation. Pair assignment never uses the answers.
    for i, item in enumerate(held):
        donor = held[i - 3]
        if donor.relation != item.relation or donor.person == item.person:
            raise ValueError("inconsistent family order")
        for kind, q in item.questions().items():
            kinds[q] = kind
            pairs.append((q, donor.questions()[kind]))
            expected[q] = item.attribute if kind == "binding" else current.get(i, item.value)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from scripts.probe_transition import child; child()")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1])],
        input=json.dumps(pairs), encoding="utf-8", capture_output=True, cwd=checkpoint, timeout=300,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    raw = json.loads(proc.stdout)
    if raw["original"] != record["answers"]:
        raise RuntimeError("cold answers differ from the requested milestone")
    scores = {}
    for kind in held[0].questions():
        probes = [(q, d) for q, d in pairs if kinds[q] == kind]
        unequal = [(q, d) for q, d in probes if expected[q] != expected[d]]
        scores[kind] = {
            "original": rate(raw["original"][q] == expected[q] for q, _ in probes),
            "no_sequence": rate(raw["no_sequence"][q] == expected[q] for q, _ in probes),
            "donor": rate(raw["swapped"][q] == expected[d] for q, d in unequal),
            "recipient": rate(raw["swapped"][q] == expected[q] for q, _ in unequal),
        }
    return dict(seed=report["seed"], track=track, round=number, scores=scores, pairs=pairs, answers=raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--track", choices=("A", "B"), default="A")
    args = parser.parse_args()
    data = probe(args.source, args.track, args.round)
    path = args.source / f"probe-{args.track}-{args.round}.json"
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
    print(path, data["scores"]["inference"])
