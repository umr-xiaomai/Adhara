"""Public structural anatomy, transition-ablation, and routing-topology audit for Adhara-SRG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from adhara_core.audit import anatomy_report, measured_active_params, topology_report, transition_ablation_report
from adhara_core.config import SRGConfig
from adhara_core.model import AdharaSRG
from adhara_core.tokenizer import ByteBPETokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit an Adhara-SRG checkpoint")
    parser.add_argument("--model-dir", type=str, default="", help="Portable checkpoint directory")
    parser.add_argument("--preset", type=str, default="verify_0.1b", help="Preset if --model-dir is omitted")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    if args.model_dir:
        model, tok = AdharaSRG.load_checkpoint(args.model_dir, device=args.device)
    else:
        cfg = SRGConfig.from_preset(args.preset)
        tok = ByteBPETokenizer(regex_version="v2")
        model = AdharaSRG(cfg).to(args.device)

    prompts = [
        "Explain why a non-layered graph can dynamically revisit units.",
        "Solve 17 + 25 step by step.",
        "Correction: blue badge now enters through the west gate instead of the east gate.",
    ]
    ids = tok.encode(prompts[0], add_bos=True, add_eos=True)
    x = torch.tensor([ids[:-1]], device=args.device, dtype=torch.long)
    y = torch.tensor([ids[1:]], device=args.device, dtype=torch.long)

    report = {
        "anatomy": anatomy_report(model),
        "measured_active_params": measured_active_params(model, x),
        "transition_ablation": transition_ablation_report(model, x, y),
        "topology": topology_report(model, tok, prompts),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
