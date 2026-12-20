"""Disjoint episodic writer training and service checks for the multi-relation benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from adhara_core import BOS_ID, EpisodicMetaSample, train_episodic_correction_meta
from scripts.multi_rel import pair_ids, rate


def utterances(f, value, variant):
    # Include declarative punctuation on both sides of the boundary.
    fact = f"{f.attribute} now has {value} as the {f.result}"
    examples = [
        (f"{fact}.", f"Correction: {fact}.", f"Suppose {fact}.", f"How is your day going, {f.person}?"),
        (f"The {f.result} for {f.attribute} is {value}.", f"Please correct the {f.result} for {f.attribute} to {value}.",
         f"If {f.attribute} used {value}, would that be different?", f"Hello {f.person}, it is nice to see you."),
        (f"An update for you: {fact}.", f"That was wrong. {fact}.",
         f"Imagine that {fact}.", f"Thank you for your help, {f.person}."),
        (f"For your information, {fact}.", f"Correction, the {f.result} for {f.attribute} is now {value}.",
         f"Suppose {f.attribute} used {value}, would that work?", f"Hello {f.person}, how is your day going?"),
        (f"Here is an update: {fact}.", f"Please correct this. {fact}.",
         f"If {f.attribute} were assigned {value}, I would be surprised.", f"Good to see you, {f.person}."),
        (f"The assigned {f.result} is now {value} for {f.attribute}.",
         f"Actually, {f.attribute} has {value} as the {f.result}.",
         f"If the {f.result} for {f.attribute} were {value}, things would change.",
         f"It was good to meet you, {f.person}."),
        (f"I can confirm that {fact}.", f"Update the {f.result} for {f.attribute}. It is {value}.",
         f"Suppose {f.attribute} were assigned {value} as the {f.result}.",
         f"How are you today, {f.person}?"),
    ]
    return dict(zip(("statement", "correction", "hypothetical", "chat"), examples[variant]))


def train_writer(model, tok, train, args):
    episodes = []
    for i, f in enumerate(train):
        other = train[(i + 3) % len(train)].value
        for category, text in utterances(f, other, (0, 1, 2, 5, 6)[(i // 3) % 5]).items():
            positive = category in ("statement", "correction")
            q, a = pair_ids(tok, f.questions()["direct"], other if positive else f.value)
            episodes.append(EpisodicMetaSample(
                [BOS_ID, *tok.encode(text, allow_special=False)], q, a, tok.encode(f.value) if positive else None,
                positive, category,
            ))
    return train_episodic_correction_meta(
        model, episodes, steps=args.meta_steps, batch_size=12, lr=0.004,
        seed=args.seed, device_arg=args.device, writer_only=True, gate_weight=4.0,
    )


def boundary(directory, held, plan, device):
    """Restart the actual service before any gate probes. The child only sees utterances."""
    stimuli = []
    for j in range(12):
        i, value = plan[j]
        f = held[i]
        messages = utterances(f, value, 3 + j % 2)
        stimuli.extend((category, message, f.questions()["direct"], value)
                       for category, message in messages.items())
    code = ("import sys; sys.path.insert(0,sys.argv[1]); "
            "from scripts.writer_eval import boundary_child; boundary_child()")
    child = subprocess.run(
        [sys.executable, "-B", "-I", "-c", code, str(Path(__file__).resolve().parents[1]), str(device)],
        input=json.dumps([(text, q) for _, text, q, _ in stimuli]), text=True, capture_output=True,
        cwd=directory, timeout=600,
    )
    if child.returncode:
        raise RuntimeError(child.stderr)
    observations = json.loads(child.stdout)
    rows = []
    for (category, message, question, value), obs in zip(stimuli, observations, strict=True):
        rows.append(dict(category=category, message=message, question=question, target=value, **obs))
    metrics = {}
    for category in ("statement", "correction", "hypothetical", "chat"):
        subset = [r for r in rows if r["category"] == category]
        metrics[category] = rate(r["wrote_slots"] > 0 for r in subset)
        metrics[category]["mean_peak"] = sum(r["max_beta"] for r in subset) / len(subset)
    metrics["immediate_correction"] = rate(r["answer"] == r["target"] for r in rows if r["category"] == "correction")
    return {"metrics": metrics, "observations": rows}


def boundary_child():
    import torch
    from adhara_core.serve import ChatRequest, SRGRuntime

    torch.set_num_threads(1)
    rt = SRGRuntime.from_dir(".", device=sys.argv[2])
    if not rt.model.online_write_trained or not rt.online_write_enabled or rt.force_online_write:
        raise RuntimeError("writer certification missing")
    slots = rt.model.unit_pool.snapshot_writable_slots()
    rows = []
    for message, q in json.load(sys.stdin):
        rt.model.unit_pool.restore_writable_slots(slots)
        result = rt.chat(ChatRequest(message=message, max_new_tokens=4))
        answer = rt.reply(ChatRequest(message=q, max_new_tokens=10, allow_write=False))
        rows.append(dict(max_beta=result["max_beta"], wrote_slots=result["wrote_slots"], answer=answer["reply"]))
    print(json.dumps(rows, allow_nan=False))


def publication(directory, held, stream, device):
    """Separate online trigger, immediate recall and confirmed durable learning."""
    from adhara_core.audit import cold_subprocess_eval
    from adhara_core.serve import ChatRequest, Feedback, SRGRuntime

    folder = directory / "published"
    retained = [f for f in held if f.person != held[0].person][-3:]
    checks = tuple(Feedback(question=q, answer=a) for f in retained for q, a in f.premises())
    rt = SRGRuntime.from_dir(directory / "writer", device=device, retention=checks, checkpoint_dir=folder)
    if not rt.online_write_enabled or rt.force_online_write:
        raise RuntimeError("writer not trained")
    i, value = stream[0]
    f = held[i]
    text = utterances(f, value, 3)["correction"]
    chat = rt.chat(ChatRequest(message=text, max_new_tokens=5))
    rt.feedback(Feedback(question=f.questions()["direct"], answer=value))
    result = rt.offline.run()
    probes = [q for g in held for q in g.questions().values()]
    initial = cold_subprocess_eval(directory / "writer", probes, max_new_tokens=10)
    # When rejected, reload the unmodified checkpoint. Never score stale published files.
    origin = folder if result["accepted"] else directory / "writer"
    rows = cold_subprocess_eval(origin, probes, max_new_tokens=10)
    return {"signal": chat, "update": result, "confirmed": True,
            "before": {row["prompt"]: row["reply"] for row in initial},
            "answers": {row["prompt"]: row["reply"] for row in rows}}


def compare_gate(source, directory, device):
    """Train a fresh writer with a turn-level context gate on the same frozen language model."""
    import torch
    from argparse import Namespace
    from dataclasses import replace
    from adhara_core import AdharaSRG
    from scripts.multi_rel import families, measure, revisions

    training = json.loads((source / "training.json").read_text(encoding="utf-8"))
    args = Namespace(seed=training["seed"], meta_steps=training["meta"]["steps"], device=device)
    original, tok = AdharaSRG.load_checkpoint(source / "writer")
    if not original.config.contextual_routing or original.config.write_context_gate:
        raise ValueError("expected a v3 writer without a context gate")
    torch.manual_seed(args.seed)
    # All original writer layers initialize before the added convolution.
    # Reinitialize both the gate and writer, with no extra training budget.
    model = AdharaSRG(replace(original.config, write_context_gate=True))
    state = model.state_dict()
    state.update({k: v for k, v in original.state_dict().items() if not k.startswith("write_head.")})
    model.load_state_dict(state, strict=True)
    data = json.loads((source / "pre.json").read_text(encoding="utf-8"))
    train, held = families(args.seed, data["edits"])
    _, plan = revisions(held, args.seed, max(12, data["edits"]))
    report = {"seed": args.seed, "meta": train_writer(model, tok, train, args)}
    model.eval().save_checkpoint(directory / "writer", tok)
    report["boundary"] = boundary(directory / "writer", held, plan, device)
    live = publication(directory, held, plan, device)
    live["metrics"] = measure(held, {0: [held[0].value, plan[0][1]]}, live["before"], live["answers"])
    report["service"] = live
    (directory / "gate.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paired writer comparison from a multi_rel_v3 run")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.source.resolve() == args.out_dir.resolve():
        parser.error("use a separate output directory")
    comparison = compare_gate(args.source, args.out_dir, args.device)
    print(json.dumps(comparison["boundary"]["metrics"]))

