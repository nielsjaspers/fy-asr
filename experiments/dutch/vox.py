import struct
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare import Utterance, rng, root, save, seconds, write_wav

from fy_asr.evaluate import normalize


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(32):
        for r in batch.to_pylist():
            b = r["audio"]["bytes"]
            assert (
                b[:4] == b"RIFF"
                and struct.unpack_from("<HHI", b, 20) == (3, 1, 16000)
                and b[50:54] == b"data"
            )
            a = np.frombuffer(
                b, dtype="<f4", offset=58, count=struct.unpack_from("<I", b, 54)[0] // 4
            )
            assert r["language"] == 9 and "-nl_" in r["audio_id"]
            if not r["speaker_id"] or not r["speaker_id"].isdigit():
                continue
            text = r["normalized_text"].strip()
            if (
                not text
                or not 1 <= len(a) / 16000 <= 30
                or not np.isfinite(a).all()
                or np.max(abs(a)) < 0.005
            ):
                continue
            key = sha256(a).hexdigest()
            yield (
                Utterance(
                    str(root / "audio" / (key + ".wav")),
                    text,
                    "vox",
                    "vox" + r["speaker_id"],
                    len(a) / 16000,
                ),
                a,
                r["audio_id"],
                r["is_gold_transcript"],
            )


def main():
    test = []
    ids = set()
    texts = set()
    audio = set()
    train = []
    for u, a, i, g in rows(next((root / "vox").glob("test*.parquet"))):
        if not g:
            continue
        if int(sha256(u.speaker.encode()).hexdigest(), 16) % 2 == 0:
            test.append(u)
        ids.add(i)
        texts.add(normalize(u.text))
        audio.add(u.audio)
        write_wav(Path(u.audio), a)
    held = {u.speaker for u in test}
    save("nl_vox", test)
    assert test
    gold = set()
    for n in range(3):
        path = root / "vox" / f"train-{n:05}-of-00003.parquet"
        for u, a, i, g in rows(path):
            if (
                u.speaker in held
                or i in ids
                or u.audio in audio
                or normalize(u.text) in texts
            ):
                continue
            train.append(u)
            ids.add(i)
            audio.add(u.audio)
            if g:
                gold.add(u.audio)
            write_wav(Path(u.audio), a)
        print(n, seconds(train) / 3600, len(gold), len(train), flush=True)
    assert seconds(train) >= 28800
    rng.shuffle(train)
    from prepare import take

    chosen = take(train, 28800)
    print(
        "B gold and non-gold hours",
        *[
            seconds([u for u in chosen if (u.audio in gold) == flag]) / 3600
            for flag in (True, False)
        ],
    )
    save("B", chosen)


if __name__ == "__main__":
    main()
