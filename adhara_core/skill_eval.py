"""One-shot checkpoint reader. No training samples, reward functions or answer keys."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

from .config import EOS_ID
from .model import AdharaSRG


def cold_request(path, **request):
    command = [sys.executable, "-B", "-c", "from adhara_core.skill_eval import main; main()", str(Path(path).resolve())]
    proc = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True, check=False)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-3000:])
    return json.loads(proc.stdout)


def cold_guard(model, tokenizer, language, skills, device):
    with tempfile.TemporaryDirectory() as path:
        folder = model.save_checkpoint(Path(path)/"weights", tokenizer)
        output = Path(path)/"distributions.pt"
        result = cold_request(folder, language=language, prompts=[q for q, _ in skills],
                              distributions=str(output), limit=max((len(a) for _, a in skills), default=1),
                              device=str(device))
        result["logp"] = torch.load(output, map_location="cpu", weights_only=True)
        return result


@torch.no_grad()
def sample(model, prompt, draws, limit, temperature, device, distributions=None):
    """Decode independent rows, keeping EOS distinguishable from truncation."""
    result = [[] for _ in range(draws)]
    ids = torch.tensor([prompt], device=device).expand(draws, -1)
    cache, finished = None, set()
    for _ in range(limit):
        out = model(ids, kv_cache=cache, use_cache=True, update_stats=False)
        cache = out["kv_cache"]
        logits = out["logits"][:, -1].float()
        if distributions is not None:
            distributions.append(logits[0].log_softmax(-1).cpu())
        if temperature:
            ids = torch.multinomial((logits / temperature).softmax(-1), 1)
        else:
            ids = logits.argmax(-1, keepdim=True)
        for i, value in enumerate(ids.flatten().tolist()):
            if i not in finished:
                result[i].append(value)
                if value == EOS_ID:
                    finished.add(i)
        if len(finished) == draws:
            break
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    job = json.load(sys.stdin)
    device = torch.device(job.get("device", "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model, _ = AdharaSRG.load_checkpoint(sys.argv[1], device=device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    nll, count = 0., 0
    for q, a in job.get("language", []):
        seq = torch.tensor([q + a], device=device)
        logits = model(seq[:, :-1], update_stats=False)["logits"][0, -len(a):].float()
        nll += float(F.cross_entropy(logits, seq[0, -len(a):], reduction="sum"))
        count += len(a)
    torch.manual_seed(job.get("seed", 0))
    start = time.perf_counter()
    outputs, logp = [], []
    draws = job.get("draws", 1)
    for q in job.get("prompts", []):
        rows = []
        path = [] if job.get("distributions") else None
        for offset in range(0, draws, job.get("batch", 8)):
            rows.extend(sample(model, q, min(draws-offset, job.get("batch", 8)),
                               job["limit"], job.get("temperature", 0.), device, path))
        outputs.append(rows)
        if path is not None:
            logp.append(torch.stack(path))
    seconds = time.perf_counter() - start
    result = dict(pid=os.getpid(), outputs=outputs, nll=nll / count if count else None,
                  seconds=seconds, generated_tokens=sum(len(y) for rows in outputs for y in rows),
                  tokens_per_second=sum(len(y) for rows in outputs for y in rows) / max(seconds, 1e-9),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    if job.get("distributions"):
        torch.save(logp, job["distributions"])
    if job.get("audit"):
        from .audit import measured_active_params
        result["cost"] = measured_active_params(model, torch.tensor([job["audit"]], device=device))
    if job.get("identity"):
        for name, fast, location in (("fast", True, device), ("reference", False, "cpu")):
            model.to(location)
            model.config.fast_dispatch = fast
            ids = torch.tensor([job["identity"]], device=location)
            out = model(ids, record_trace=True, update_stats=False)
            result[name] = dict(logits=out["logits"].float().cpu().tolist(),
                                routes=out["trace"]["unit_tensor"].tolist(),
                                members=out["trace"]["member_tensor"].tolist(),
                                answer=sample(model, job.get("answer_prompt", job["identity"]),
                                              1, job["limit"], 0., location)[0])
    print(json.dumps(result, allow_nan=False))
