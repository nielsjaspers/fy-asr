import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pack_data import inputs
from prepare import root
from torch.utils.data import DataLoader

from fy_asr.train import (
    BASE_MODEL,
    Collator,
    _model,
    latest_checkpoint,
    save_checkpoint,
)

adapter = Path("models/open-lora/adapter")


def schedule(arm, seed):
    packs = json.loads((root / "packs.json").read_text())

    def load(k):
        assert (
            packs[k]["sha"]
            == hashlib.sha256((root / f"{k}.jsonl").read_bytes()).hexdigest()
        )
        rows = inputs(k)
        ws = [[rows[i] for i in w] for w in packs[k]["windows"]]
        random.Random(seed).shuffle(ws)
        return ws

    core = load("core")
    extra = load(arm)
    n = len(core) + len(extra)
    assert n % 8 == 0
    m = len(extra)
    return [
        extra.pop() if (i + 1) * m // n > i * m // n else core.pop() for i in range(n)
    ]


def fingerprint(arm, seed):
    h = hashlib.sha256(str((arm, seed)).encode())
    for p in [
        Path(__file__),
        Path(__file__).with_name("pack_data.py"),
        adapter / "adapter_model.safetensors",
        adapter / "adapter_config.json",
        root / "packs.json",
    ]:
        h.update(p.read_bytes())
    return h.hexdigest()


def fit(arm, seed):
    torch.mps.set_per_process_memory_fraction(0.75)
    torch.set_num_threads(3)
    out = root / f"{arm}{seed}"
    sig = fingerprint(arm, seed)
    ws = schedule(arm, seed)
    steps = len(ws) // 8
    checkpoint = latest_checkpoint(out)
    state = None
    start = 0
    if checkpoint:
        state = torch.load(
            checkpoint / "state.pt", map_location="cpu", weights_only=False
        )
        assert state["signature"] == sig
        start = state["step"]
        if start == steps:
            return
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = _model(
        BASE_MODEL, 32, checkpoint / "weights" if checkpoint else adapter, False
    ).to("mps")  # pyright: ignore[reportArgumentType]
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params
    opt = torch.optim.AdamW(params, lr=2e-4)
    warm = steps // 10
    lr = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, (steps - s) / (steps - warm))
    )
    loader = DataLoader(
        ws[start * 8 :],  # pyright: ignore[reportArgumentType]
        collate_fn=Collator(BASE_MODEL),
        num_workers=2,
        generator=torch.Generator().manual_seed(seed),
    )
    if state is not None:
        opt.load_state_dict(state["opt"])
        lr.load_state_dict(state["lr"])
        torch.set_rng_state(state["cpu"])
        torch.mps.set_rng_state(state["mps"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
    print(arm, seed, start, steps, sig, flush=True)
    begin = time.time()
    losses = []
    for i, batch in enumerate(loader, start * 8 + 1):
        with torch.autocast("mps", dtype=torch.bfloat16):
            loss = model(**{k: v.to("mps") for k, v in batch.items()}).loss
        (loss / 8).backward()
        losses.append(loss.item())
        if i % 8:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        opt.zero_grad()
        s = i // 8
        if s % 10 == 0 or s in (start + 1, steps):
            print(
                time.strftime("%FT%TZ", time.gmtime()),
                arm,
                seed,
                s,
                steps,
                round(np.mean(losses), 5),
                round((time.time() - begin) / (s - start) * (steps - s) / 3600, 3),
                "h left",
                flush=True,
            )
            losses.clear()
        if s % 50 == 0 or s == steps:
            save_checkpoint(
                out,
                model,
                True,
                {
                    "step": s,
                    "signature": sig,
                    "opt": opt.state_dict(),
                    "lr": lr.state_dict(),
                    "cpu": torch.get_rng_state(),
                    "mps": torch.mps.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            )
    final = latest_checkpoint(out)
    assert final is not None and final.name == f"{steps:07d}"


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
