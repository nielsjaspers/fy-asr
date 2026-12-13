import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from decode import batch
from paths import datasets, models, root, sha
from power import battery, note

from fy_asr.audio import load_audio, read_wav
from fy_asr.subtitles import build_cues, to_srt
from fy_asr.whisper import WhisperTranscriber


def signature(rows, artifact, key, beams):
    return hashlib.sha256(repr((rows, artifact, key, beams)).encode()).hexdigest()


def measure(model, name, artifact, key, rows, beams):
    long = key == "long"
    folder = root / "predictions" / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{key}-{beams}.json"
    sig = signature(rows, artifact, key, beams)
    done = {}
    if path.exists():
        data = json.loads(path.read_text())
        assert data["sha"] == sig
        done = {int(i): v for i, v in data["items"].items()}
    order = sorted(range(len(rows)), key=lambda i: rows[i].duration)
    size = 1 if long or key == "bhc" else 12
    start = time.time()
    previous = len(done)
    for j in range(0, len(order), size):
        ids = order[j : j + size]
        if all(i in done for i in ids):
            continue
        if long:
            i = ids[0]
            words = model.long_form(load_audio(Path(rows[i].audio)))
            cues = build_cues(words)
            (folder / f"long-{beams}-{i}.srt").write_text(to_srt(cues))
            done[i] = {
                "text": " ".join(w.text for w in words),
                "cues": [asdict(c) for c in cues],
            }
        elif key == "bhc":
            i = ids[0]
            done[i] = {"text": model.text(read_wav(Path(rows[i].audio)))}
        else:
            values = batch(model, [rows[i] for i in ids])
            done.update(zip(ids, ({"text": h} for h in values), strict=True))
        if long or len(done) % 120 == 0 or len(done) == len(rows):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"sha": sig, "items": done}, ensure_ascii=False))
            tmp.replace(path)
            charge, ac = battery()
            eta = (
                (time.time() - start)
                / (len(done) - previous)
                * (len(rows) - len(done))
                / 60
            )
            note(
                f"{name} {key} beam {beams} {len(done)}/{len(rows)} ETA {eta:.1f}min battery {charge}% AC={ac}"
            )
            if charge <= 20:
                raise SystemExit(75)
    assert sorted(done) == list(range(len(rows)))


def main():
    torch.mps.set_per_process_memory_fraction(0.75)
    torch.set_num_threads(3)
    sets = datasets()
    for name, path in models.items():
        artifact = sha(path / "model.safetensors")
        for beams in (1, 5):
            model = WhisperTranscriber(str(path), beams=beams)
            assert {p.dtype for p in model.model.parameters()} == {torch.float16}
            assert model.device == "mps" and model.language == "nl"
            note(f"{name} beam {beams} MPS float16 nl {artifact}")
            for key, rows in sets.items():
                if beams == 1 or key == "long":
                    measure(model, name, artifact, key, rows, beams)
            del model
            gc.collect()
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
