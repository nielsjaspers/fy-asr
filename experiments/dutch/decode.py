import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from prepare import prep, read, root
from transformers.utils.hub import cached_file

from fy_asr.audio import read_wav
from fy_asr.corpora import read_manifest
from fy_asr.train import BASE_MODEL, latest_checkpoint, merge
from fy_asr.whisper import WhisperTranscriber


def tests():
    rows = read_manifest(prep / "test.jsonl")
    return {
        "bhc": read_manifest(prep / "test_bhc.jsonl"),
        "cv22": [u for u in rows if u.source == "cv22"],
        "fris": [u for u in rows if u.source == "fris"],
        "nl_vox": read("nl_vox"),
        "nl_bhc": read("nl_bhc"),
    }


@torch.inference_mode()
def batch(model, rows):
    audio = [read_wav(Path(u.audio)) for u in rows]
    if any(len(a) > 480000 for a in audio):
        return [model.text(a) for a in audio]
    x = model.features(
        audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
    )
    y = model.model.generate(
        x.input_features.to("mps", torch.float16),
        attention_mask=x.attention_mask.to("mps"),
        language="nl",
        task="transcribe",
        num_beams=1,
        do_sample=False,
    )
    return [
        t.strip() for t in model.tokenizer.batch_decode(y, skip_special_tokens=True)
    ]


def decode(name):
    torch.mps.set_per_process_memory_fraction(0.75)
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        if name == "base":
            model_id = BASE_MODEL
        elif name == "orig":
            model_id = "models/open-lora/model"
        else:
            checkpoint = latest_checkpoint(root / name)
            assert checkpoint is not None, f"Missing checkpoint for {name}"
            packs = json.loads((root / "packs.json").read_text())
            assert int(checkpoint.name) * 8 == sum(
                len(packs[k]["windows"]) for k in ["core", name[0]]
            )
            model_id = str(merge(BASE_MODEL, checkpoint / "weights", Path(tmp)))
        cached = cached_file(model_id, "model.safetensors", local_files_only=True)
        assert cached is not None
        artifact = Path(cached)
        with artifact.open("rb") as f:
            model_sha = hashlib.file_digest(f, "sha256").hexdigest()
        model = WhisperTranscriber(model_id)
        for key, rows in tests().items():
            if name == "base" and not key.startswith("nl_"):
                continue
            path = root / f"{name}-{key}.json"
            sig = hashlib.sha256(repr(rows).encode()).hexdigest()
            order = sorted(range(len(rows)), key=lambda i: rows[i].duration)
            done = {}
            if path.exists():
                data = json.loads(path.read_text())
                assert sig == data["sha"] and model_sha == data["model_sha"], (
                    "stale hypotheses"
                )
                done = {int(i): s for i, s in data["hyps"].items()}
            begin = time.time()
            for start in range(0, len(order), 12):
                ids = order[start : start + 12]
                if all(i in done for i in ids):
                    continue
                done.update(zip(ids, batch(model, [rows[i] for i in ids]), strict=True))
                if len(done) % 240 == 0 or len(done) == len(rows):
                    tmpfile = path.with_suffix(".tmp")
                    tmpfile.write_text(
                        json.dumps(
                            {"sha": sig, "model_sha": model_sha, "hyps": done},
                            ensure_ascii=False,
                        )
                    )
                    tmpfile.replace(path)
                    print(
                        name,
                        key,
                        len(done),
                        len(rows),
                        round(time.time() - begin, 1),
                        flush=True,
                    )
            assert sorted(done) == list(range(len(rows)))


if __name__ == "__main__":
    decode(sys.argv[1])
