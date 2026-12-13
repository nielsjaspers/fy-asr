from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from fit_lora import schedule
from prepare import prep, read, read_manifest, seconds

from fy_asr.evaluate import normalize


def hashes(us):
    return {sha256(Path(u.audio).read_bytes()).digest() for u in us}


def audit():
    bv = read("nl_vox")
    bn = read("nl_bhc")
    bh = read_manifest(prep / "test_bhc.jsonl")
    held = {u.speaker for u in bh}
    assert len(held) == 9 and {u.speaker for u in bn} <= held
    test = bh + bn + bv + read_manifest(prep / "test.jsonl")
    digests = hashes(test)
    print("test clips", len(test), "distinct", len(digests), flush=True)
    by = {}
    core = None
    for k in ["core", *"ABCD"]:
        us = read(k)
        assert not {u.speaker for u in us} & {u.speaker for u in test}
        assert not hashes(us) & digests
        if k == "B":
            assert not {normalize(u.text) for u in us} & {normalize(u.text) for u in bv}
        if k == "core":
            continue
        ws = schedule(k, 17)
        shared = [[u.audio for u in w] for w in ws if w[0].source != "extra"]
        if core is None:
            core = shared
        assert core == shared
        print(
            k,
            len(ws) // 8,
            "steps",
            len(shared),
            "core windows",
            len(ws) - len(shared),
            "extra windows",
            flush=True,
        )
        if k in "CD":
            by[k] = defaultdict(float)
            for u in us:
                by[k][u.speaker, u.recording.split("-")[2]] += u.duration
            print(
                k,
                "BHC2 hours",
                seconds([u for u in us if "BHC2" in u.recording]) / 3600,
            )
    assert by["C"].keys() == by["D"].keys()
    diffs = [abs(by["C"][k] - by["D"][k]) for k in by["C"]]
    print("speaker-periods", len(diffs), "max difference seconds", max(diffs))
    assert max(diffs) < 2


if __name__ == "__main__":
    audit()
