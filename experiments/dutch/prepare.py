import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from fy_asr.audio import load_audio, write_wav
from fy_asr.corpora import BHC_ZIP, Utterance, bhc_text, read_manifest, textgrid_tier

root = Path("data/point2")
prep = Path("data/prepared")
rng = random.Random(434)


def seconds(rows):
    return sum(u.duration for u in rows)


def take(rows, limit):
    chosen = []
    for u in rows:
        if u.duration <= limit:
            chosen.append(u)
            limit -= u.duration
    return chosen


def save(name, rows):
    print(
        name,
        len(rows),
        seconds(rows) / 3600,
        len({u.speaker for u in rows}),
        flush=True,
    )
    with (root / f"{name}.jsonl").open("w") as f:
        for u in rows:
            print(json.dumps(asdict(u), ensure_ascii=False), file=f)


def read(name):
    return [
        Utterance(**json.loads(l))
        for l in (root / f"{name}.jsonl").read_text().splitlines()
    ]


def prepare_bhc():
    held = {u.speaker for u in read_manifest(prep / "test_bhc.jsonl")}
    assert len(held) == 9
    fy = defaultdict(list)
    for u in read_manifest(prep / "train_bhc.jsonl"):
        if u.recording.endswith("-S") and u.speaker not in held:
            fy[u.recording.replace("-F-", "-N-")].append(u)
    with zipfile.ZipFile(Path("data/raw/boarnsterhim") / BHC_ZIP) as z:
        nl = {}
        paths = {}
        for n in sorted(z.namelist()):
            if not re.fullmatch(r"Data/BHC[12]/Dutch/Spontaneous/[^/]+\.TextGrid", n):
                continue
            stem = Path(n).stem
            paths[stem] = n.replace(".TextGrid", ".WAV")
            nl[stem] = [
                Utterance(
                    str(root / "audio" / f"{stem}_{i}.wav"),
                    v[0],
                    "bhc",
                    "bhc" + stem[:3],
                    round(b - a, 3),
                    stem,
                    round(a, 3),
                    v[1],
                )
                for i, (a, b, t) in enumerate(
                    textgrid_tier(z.read(n).decode(), "orthographic")
                )
                if (v := bhc_text(t)) and 0 < b - a <= 30
            ]
        candidates = sorted(fy.keys() & nl.keys())
        rng.shuffle(candidates)
        c = []
        d = []
        test = []
        for k in candidates:
            limit = min(
                8 * 3600 - seconds(c),
                8 * 3600 - seconds(d),
                seconds(fy[k]),
                seconds(nl[k]),
                300,
            )
            if limit < 1:
                break
            pair = []
            for rows in [fy[k], nl[k]]:
                start = rng.uniform(0, seconds(rows) - limit)
                i = 0
                while rows[i].duration <= start:
                    start -= rows[i].duration
                    i += 1
                pair.append(take(rows[i:], limit))
            if abs(seconds(pair[0]) - seconds(pair[1])) < 2 and all(pair):
                c += pair[0]
                d += pair[1]
        for k, rows in nl.items():
            if "bhc" + k[:3] in held and k.endswith("BHC2-S"):
                test += rows
        assert min(seconds(c), seconds(d)) > 28770 and test
        assert not {u.speaker for u in c + d} & held
        assert {u.recording.replace("-F-", "-N-") for u in c} == {
            u.recording for u in d
        }
        print(
            "periods",
            *[
                Counter(u.recording.split("-")[2] for u in rows)
                for rows in [c, d, test]
            ],
            flush=True,
        )
        (root / "audio").mkdir(exist_ok=True)
        for stem in sorted({u.recording for u in d + test}):
            rows = [u for u in d + test if u.recording == stem]
            if all(Path(u.audio).exists() for u in rows):
                continue
            audio = load_audio(z.read(paths[stem]))
            for u in rows:
                a = round(u.offset * 16000)
                write_wav(Path(u.audio), audio[a : a + round(u.duration * 16000)])
        save("C", c)
        save("D", d)
        save("nl_bhc", test)


def prepare_open():
    rows = read_manifest(prep / "train.jsonl")
    conv = [u for u in rows if u.source == "fris" and u.duration <= 30]
    cv = [u for u in rows if u.source == "cv22"]
    rng.shuffle(cv)
    core = conv + take(cv, 32 * 3600 - seconds(conv))
    used = {u.audio for u in core}
    save("core", core)
    save("A", take([u for u in cv if u.audio not in used], 28800))


if __name__ == "__main__":
    (root / "audio").mkdir(exist_ok=True, parents=True)
    prepare_open()
    prepare_bhc()
