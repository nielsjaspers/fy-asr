import hashlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from audit_full import complete, prep, root
from power import battery, note
from torch.utils.data import DataLoader
from transformers.utils.hub import cached_file

from fy_asr.train import (
    Collator,
    TrainConfig,
    _dev_loss,
    _model,
    export,
    latest_checkpoint,
    pack,
    read_manifest,
    save_checkpoint,
)


def train(config):
    torch.mps.set_per_process_memory_fraction(0.75)
    assert torch.backends.mps.is_available()
    device = "mps"
    cached = cached_file(config.base, "model.safetensors", local_files_only=True)
    assert cached is not None
    assert (
        Path(cached).parent.name
        == (Path(__file__).with_name("base_revision")).read_text().strip()
    )
    checkpoint = latest_checkpoint(config.out)
    sig = hashlib.sha256(repr(config).encode())
    for path in [
        *config.train,
        config.dev,
        Path(__file__),
        Path(__file__).with_name("audit_full.py"),
        Path(__file__).with_name("base_revision"),
    ]:
        sig.update(path.read_bytes())
    signature = sig.hexdigest()
    np.random.seed(config.seed)
    random.seed(config.seed)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)

    train_set = [u for path in config.train for u in read_manifest(path)]
    repeat = dict(config.repeat)
    dev_windows = pack(read_manifest(config.dev), random.Random(config.seed))
    dev_loader = DataLoader(
        dev_windows[: config.dev_windows],  # pyright: ignore[reportArgumentType]
        collate_fn=Collator(config.base),
        num_workers=2,
    )
    epochs = [pack(train_set, rng, repeat) for _ in range(config.epochs)]
    epochs = [complete(w) for w in epochs]
    total_steps = sum(len(w) for w in epochs) // config.accumulate
    warmup = max(1, min(config.warmup_steps, total_steps // 10))

    init = checkpoint / "weights" if checkpoint else config.init
    model = _model(config.base, config.lora_rank, init, config.full).to(device)  # pyright: ignore[reportArgumentType]
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {count:,}", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(
            (s + 1) / warmup,
            max(0.0, (total_steps - s) / (total_steps - warmup)),
        ),
    )

    best = math.inf
    step = start_epoch = start_window = 0
    if checkpoint:
        state = torch.load(
            checkpoint / "state.pt", map_location="cpu", weights_only=False
        )
        assert state["signature"] == signature
        if state["total_steps"] != total_steps:
            raise ValueError(
                f"{checkpoint} belongs to a run with other data or settings"
            )
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step, best = state["step"], state["best"]
        start_epoch, start_window = state["epoch"], state["window"]
        print(f"resuming from {checkpoint} at step {step}", flush=True)
        torch.set_rng_state(state["cpu"])
        torch.mps.set_rng_state(state["mps"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        del state
    note(f"running from step {step}/{total_steps}, {count} trainable weights")
    resumed_at = step
    started = time.time()
    losses: list[float] = []
    model.train()
    for epoch in range(start_epoch, len(epochs)):
        skip = start_window if epoch == start_epoch else 0
        loader = DataLoader(
            epochs[epoch][skip:],  # pyright: ignore[reportArgumentType]
            collate_fn=Collator(config.base),
            num_workers=3,
            generator=torch.Generator().manual_seed(config.seed + epoch)
            if skip
            else None,
        )
        for i, batch in enumerate(loader, start=skip + 1):
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            (loss / config.accumulate).backward()
            losses.append(loss.item())
            if i % config.accumulate:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 10 == 0 or step == resumed_at + 1 or step == total_steps:
                done = step - resumed_at
                hours = (time.time() - started) / done * (total_steps - step) / 3600
                print(
                    f"epoch {epoch} step {step}/{total_steps} "
                    f"loss {sum(losses) / len(losses):.3f} "
                    f"lr {schedule.get_last_lr()[0]:.2e} eta {hours:.1f} h",
                    flush=True,
                )
                charge, ac = battery()
                note(
                    f"step {step}/{total_steps} loss {np.mean(losses):.4f} {(time.time() - started) / done:.2f}s/update ETA {hours:.2f}h battery {charge}% AC={ac}"
                )
                losses.clear()
            before_dev = (step + 1) % config.eval_every == 0 or step + 1 == total_steps
            critical = (before_dev and battery()[0] <= 25) or (
                step % 5 == 0 and battery()[0] <= 20
            )
            evaluate = step % config.eval_every == 0 or step == total_steps
            improved = False
            if evaluate:
                dev = _dev_loss(model, dev_loader, device)
                print(f"step {step} dev loss {dev:.3f}", flush=True)
                assert math.isfinite(dev)
                note(f"dev step {step} loss {dev:.6f} improved={dev < best}")
                improved = dev < best
                best = min(best, dev)
            if evaluate or critical or step % 100 == 0:
                save_checkpoint(
                    config.out,
                    model,
                    improved,
                    {
                        "signature": signature,
                        "cpu": torch.get_rng_state(),
                        "mps": torch.mps.get_rng_state(),
                        "numpy": np.random.get_state(),
                        "python": random.getstate(),
                        "total_steps": total_steps,
                        "step": step,
                        "epoch": epoch,
                        "window": i,
                        "best": best,
                        "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(),
                    },
                )
                note(f"checkpoint {step}, best dev {best:.6f}")
                if critical:
                    note("low battery, checkpoint complete")
                    raise SystemExit(75)
    final = latest_checkpoint(config.out)
    assert final is not None
    assert step == total_steps and math.isfinite(best)
    return export(config.base, final / "best", config.out / "model")


if __name__ == "__main__":
    train(
        TrainConfig(
            (prep / "train.jsonl", root / "vox.jsonl"),
            prep / "dev.jsonl",
            root / "run",
            lr=1e-5,
            full=True,
        )
    )
