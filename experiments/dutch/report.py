import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from decode import root, tests
from pack_data import inputs
from paired import Paired, estimate

from fy_asr import codeswitch as cs
from fy_asr.evaluate import normalize, score


def load(name, key, rows):
    data = json.loads((root / f"{name}-{key}.json").read_text())
    assert data["sha"] == hashlib.sha256(repr(rows).encode()).hexdigest()
    assert len(data["hyps"]) == len(rows)
    return [data["hyps"][str(i)] for i in range(len(rows))], data["model_sha"]


def identity(t):
    return t.speaker, t.unit, t.item, t.position, t.word, t.bracket, t.tag


def count(mask):
    return int(mask.sum())


def report(names):
    raw = Path("data/raw/wordlists")
    tag = cs.Tagger.load(raw)
    gloss = cs.Glosses.load(raw)
    eq = cs.Equivalence(tag, gloss)
    sets = tests()
    counts = cs.training_counts(Path("data/prepared/train.jsonl"))
    rows = sets["bhc"]
    ref = cs.tokens(rows, [""] * len(rows), tag)
    m = np.array([t.bracket == "switch" and t.tag != "filler" for t in ref])
    r = np.array([not t.bracket and t.tag != "filler" for t in ref])
    fy = r & np.array([t.tag == "fy" for t in ref])
    cells = np.array([cs._cell(t.word, counts) for t in ref])
    paired = Paired([t.speaker for t in ref], cells, m, r)
    assert paired.n[0] == m.sum() == 265
    vocab = {
        k: {w for u in inputs(k) for w in normalize(u.text).split()} for k in "ABCD"
    }
    unseen = {
        ks: m & np.array([all(t.word not in vocab[k] for k in ks) for t in ref])
        for ks in ("ABCD", "AB", "CD")
    }
    masks = {"marked": m, "rest": r, "fy": fy, **unseen}
    models = {}
    boot = {}
    speaker = {}
    for name in names:
        result = models[name] = {"recognition": {}}
        toks = None
        artifacts = set()
        for key, us in sets.items():
            if name == "base" and not key.startswith("nl_"):
                continue
            hyps, sha = load(name, key, us)
            artifacts.add(sha)
            sc = score([u.text for u in us], hyps)
            result["recognition"][key] = [
                round(100 * sc.wer, 3),
                round(100 * sc.cer, 3),
                sc.items,
            ]
            if key == "bhc":
                toks = cs.tokens(us, hyps, tag)
        assert len(artifacts) == 1
        result["weights"] = artifacts.pop()
        if name == "base":
            continue
        assert toks is not None
        assert list(map(identity, ref)) == list(map(identity, toks))
        sub = np.array([t.outcome == "sub" for t in toks])
        stats = boot[name] = {}
        per = speaker[name] = {}
        totals = result["errors"] = {}
        for rule in ("strict", "symmetric Wiktionary"):
            err = np.array(
                [t.outcome != "ok" and not eq.accepts(t, rule) for t in toks]
            )
            totals[rule] = {k: count(mask & err) for k, mask in masks.items()}
            stats[rule] = paired.scores(err)
            per[rule] = [
                count(mask & err) for mask in [m & (paired.s == i) for i in range(9)]
            ]
            if rule == "strict":
                for k, mask in unseen.items():
                    stats[rule]["unseen_" + k] = paired.rate(mask, err)
                stats[rule]["deletion"] = paired.rate(m, err & ~sub)
        result["speaker_errors"] = per
        directions = {}
        out = np.array([tag.tag(t.hyp) for t in toks])
        for label, mask, change in [
            ("marked_to_fy", m, sub & (out == "fy")),
            ("fy_to_nl", fy, sub & (out == "nl")),
        ]:
            reverse = label == "fy_to_nl"
            evidence = np.array(
                [
                    bool(
                        gloss.translation(t.hyp, t.word)
                        if reverse
                        else gloss.translation(t.word, t.hyp)
                    )
                    for t in toks
                ]
            )
            directions[label] = [
                count(mask & change),
                count(mask & change & evidence),
                count(mask),
            ]
            stats["strict"][label] = paired.rate(mask, change)
            stats["strict"][label + "_gloss"] = paired.rate(mask, change & evidence)
        result["directions"] = directions
        result["rates"] = {
            rule: {k: estimate(v) for k, v in values.items()}
            for rule, values in stats.items()
        }
    comparisons = {}
    for a, b in [
        ("B17", "A17"),
        ("D17", "C17"),
        ("C17", "A17"),
        ("D17", "B17"),
        ("B73", "A73"),
        *((n, "orig") for n in boot if n != "orig"),
    ]:
        if a not in boot or b not in boot:
            continue
        contrast = comparisons[a + "-" + b] = {}
        for rule, values in boot[a].items():
            contrast[rule] = {
                k: estimate(v - boot[b][rule][k]) for k, v in values.items()
            }
            contrast[rule]["speaker_error_changes"] = (
                np.array(speaker[a][rule]) - speaker[b][rule]
            ).tolist()
    return {
        "denominators": {k: count(v) for k, v in masks.items()},
        "speaker_marked": [count(m & (paired.s == i)) for i in range(9)],
        "models": models,
        "changes": comparisons,
    }


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1:]), indent=2, allow_nan=False))
