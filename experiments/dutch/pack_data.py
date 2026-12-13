import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from prepare import read, root, seconds

from fy_asr.audio import read_wav
from fy_asr.codeswitch import Tagger
from fy_asr.evaluate import normalize
from fy_asr.train import BASE_MODEL, Collator, _fill, gap


def standard(u):
    text = " ".join(
        re.sub(r"[^\w\s'\-]", " ", u.text.lower().replace("’", "'")).split()
    )
    assert text
    return replace(
        u, text=text, source="extra", recording=u.recording or "loose", offset=0
    )


def inputs(k):
    rows = read(k)
    return rows if k == "core" else [standard(u) for u in rows]


def windows(rows):
    rec = defaultdict(list)
    for u in rows:
        rec[u.recording].append(u)
    for name in rec:
        if name in ("", "loose"):
            random.Random(445).shuffle(rec[name])
        else:
            rec[name].sort(key=lambda u: u.offset)
    stream = [u for k in sorted(rec) for u in rec[k]]
    return _fill(stream, random.Random(0), False)


def split(ws, n):
    while len(ws) < n:
        i = max(
            (i for i, w in enumerate(ws) if len(w) > 1), key=lambda i: seconds(ws[i])
        )
        w = ws.pop(i)
        j = min(range(1, len(w)), key=lambda j: abs(seconds(w[:j]) - seconds(w) / 2))
        ws.extend([w[:j], w[j:]])


def main():
    tagger = Tagger.load(Path("data/raw/wordlists"))
    col = Collator(BASE_MODEL)
    data = {k: inputs(k) for k in ["core", *"ABCD"]}
    sets = {k: windows(us) for k, us in data.items()}
    size = max(len(sets[k]) for k in "ABCD")
    split(sets["core"], len(sets["core"]) + (-(size + len(sets["core"]))) % 8)
    packs = {}
    for k, ws in sets.items():
        us = data[k]
        index = {u.audio: i for i, u in enumerate(us)}
        assert (
            len(index) == len(us)
            and abs(seconds(us) - (115200 if k == "core" else 28800)) < 30
        )
        if k != "core":
            split(ws, size)
        assert sorted(index[u.audio] for w in ws for u in w) == list(range(len(us)))
        lens = [len(col._sequence(w)[0]) for w in ws]
        assert max(lens) <= 449
        levels = []
        lengths = []
        for w in ws:
            samples = 0
            for j, u in enumerate(w):
                a = read_wav(Path(u.audio))
                assert abs(len(a) / 16000 - u.duration) < 0.05, (
                    k,
                    index[u.audio],
                    len(a) / 16000,
                    u.duration,
                )
                levels.append(float(np.sqrt(np.mean(a * a))))
                samples += len(a) + (int(gap(w[j - 1], u) * 16000) if j else 0)
            lengths.append(samples / 16000)
        tags = Counter(tagger.tag(t) for u in us for t in normalize(u.text).split())
        print(
            k,
            len(ws),
            seconds(us) / 3600,
            sum(lengths) / 3600,
            max(lengths),
            max(lens),
            sum(lens),
            tags,
            "rms",
            np.percentile(levels, [0, 1, 50]),
            "silent",
            sum(v == 0 for v in levels),
            flush=True,
        )
        assert max(lengths) < 30.01
        packs[k] = {
            "sha": sha256((root / f"{k}.jsonl").read_bytes()).hexdigest(),
            "windows": [[index[u.audio] for u in w] for w in ws],
        }
    tmp = root / "packs.tmp"
    tmp.write_text(json.dumps(packs))
    tmp.replace(root / "packs.json")


if __name__ == "__main__":
    main()
