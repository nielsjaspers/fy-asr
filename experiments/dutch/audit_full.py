import json
import os
import random
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from pack_data import standard
from prepare import prep, read, seconds, take
from prepare import root as prior
from vox import rows

from fy_asr.evaluate import normalize
from fy_asr.train import BASE_MODEL, Collator, pack, read_manifest, read_wav

root = Path("data/full-dutch")


def resolve_b():
    selected = read("B")
    assert len(selected) == 3708
    assert (
        sha256((prior / "B.jsonl").read_bytes()).hexdigest()
        == json.loads((prior / "packs.json").read_text())["B"]["sha"]
    )
    held = read("nl_vox")
    ids = set()
    audio = set()
    texts = set()
    pool = []
    for u, a, i, g in rows(next((prior / "vox").glob("test*.parquet"))):
        ids.add(i)
        audio.add(u.audio)
        texts.add(normalize(u.text))
    speakers = {u.speaker for u in held}
    assert len(speakers) == 39 and all(u.audio in audio for u in held)
    wanted = {u.audio for u in selected}
    for f in sorted((prior / "vox").glob("train*.parquet")):
        for u, a, i, g in rows(f):
            if (
                u.speaker in speakers
                or i in ids
                or u.audio in audio
                or normalize(u.text) in texts
            ):
                continue
            if u.audio in wanted:
                assert g and np.array_equal(
                    read_wav(Path(u.audio)),
                    (np.clip(a, -1, 1) * 32767).astype(np.int16).astype(np.float32)
                    / 32768,
                )
            pool.append(u)
            ids.add(i)
            audio.add(u.audio)
    random.Random(434).shuffle(pool)
    assert [asdict(u) | {"bracketed": []} for u in take(pool, 28800)] == [
        asdict(u) for u in selected
    ]
    return [replace(u, text=standard(u).text) for u in selected]


def complete(ws):
    missing = (-len(ws)) % 8
    for i in range(len(ws) - 1, -1, -1):
        if not missing:
            break
        if len(ws[i]) >= 2:
            w = ws[i]
            cut = len(w) // 2
            ws[i : i + 1] = [w[:cut], w[cut:]]
            missing -= 1
    assert len(ws) % 8 == 0
    return ws


def digest(u):
    return sha256(Path(u.audio).read_bytes()).digest()


def audit():
    root.mkdir(exist_ok=True, parents=True)
    base = read_manifest(prep / "train.jsonl")
    assert len(base) == 40456 and {u.source for u in base} == {"fris", "cv22"}
    assert (
        sha256((prep / "train.jsonl").read_bytes()).hexdigest()
        == "3eb5a05c91576eb516b6f1438895dbcffbdd4a6b72ccb777a4cd084a7b30f6b1"
    )
    dutch = resolve_b()
    path = root / "vox.jsonl.tmp"
    path.write_text(
        "".join(
            json.dumps(asdict(u) | {"audio": os.path.relpath(u.audio, root)}) + "\n"
            for u in dutch
        )
    )
    combined = base + read_manifest(path)
    assert len({Path(u.audio).resolve() for u in combined}) == len(combined)
    held = (
        [
            u
            for k in ("dev", "test", "test_bhc")
            for u in read_manifest(prep / f"{k}.jsonl")
        ]
        + read("nl_bhc")
        + read("nl_vox")
    )
    assert not {u.speaker for u in combined} & {u.speaker for u in held}
    assert not {digest(u) for u in combined} & {digest(u) for u in held}
    assert not {digest(u) for u in base} & {digest(u) for u in dutch}
    print(
        "Rows",
        Counter(u.source for u in combined),
        "Dutch hours",
        seconds(dutch) / 3600,
        "held",
        len(held),
        "no WAV or speaker ID overlap",
    )
    col = Collator(BASE_MODEL)
    for data in [base, combined]:
        rng = random.Random(0)
        for epoch in range(2):
            ws = pack(data, rng, {"fris": 2})
            stock = len(ws) // 8
            if data is combined:
                complete(ws)
                assert Counter(u.audio for w in ws for u in w) == Counter(
                    {
                        u.audio: 2 if u.source == "fris" else 1
                        for u in data
                        if u.duration <= 30
                    }
                )
                assert all(len(col._sequence(w)[0]) <= 449 for w in ws)
            print(
                epoch,
                "stock steps",
                stock,
                "actual steps",
                len(ws) // 8,
                "hours before tail drop",
                sum(seconds(w) for w in ws) / 3600,
            )

    path.replace(root / "vox.jsonl")


if __name__ == "__main__":
    audit()
