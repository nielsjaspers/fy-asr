import json
import sys

import jiwer
import numpy as np
from paired import Paired, estimate
from report import Path, cs, inputs, load, normalize, tests


def flipped(rows, hyps):
    out = []
    for u, h in zip(rows, hyps, strict=True):
        words = normalize(u.text).split()
        if not words:
            continue
        errors = [False] * len(words)
        for c in jiwer.process_words(
            " ".join(words[::-1]), " ".join(normalize(h).split()[::-1])
        ).alignments[0]:
            if c.type in ("delete", "substitute"):
                errors[c.ref_start_idx : c.ref_end_idx] = [True] * (
                    c.ref_end_idx - c.ref_start_idx
                )
        out.extend(errors[::-1])
    return np.array(out)


def check(names):
    sets = tests()
    rows = sets["bhc"]
    tag = cs.Tagger.load(Path("data/raw/wordlists"))
    ref = cs.tokens(rows, [""] * len(rows), tag)
    m = np.array([t.bracket == "switch" and t.tag != "filler" for t in ref])
    r = np.array([not t.bracket and t.tag != "filler" for t in ref])
    counts = cs.training_counts(Path("data/prepared/train.jsonl"))
    p = Paired(
        [t.speaker for t in ref],
        np.array([cs._cell(t.word, counts) for t in ref]),
        m,
        r,
    )
    dominant = p.s == np.bincount(p.s[m]).argmax()
    eight = Paired([t.speaker for t in ref], p.cells, m, r)
    eight.draws[1:] = 0
    eight.draws[1:, np.unique(p.s[~dominant])] = np.random.default_rng(
        2026
    ).multinomial(8, [1 / 8] * 8, 10000)
    vocab = {
        k: {w for u in inputs(k) for w in normalize(u.text).split()} for k in "ABCD"
    }
    reverse = {}
    err = {}
    out = {}
    rates = {}
    for n in names:
        hyps, _ = load(n, "bhc", rows)
        toks = cs.tokens(rows, hyps, tag)
        err[n] = np.array([t.outcome != "ok" for t in toks])
        reverse[n] = flipped(rows, hyps)
        assert len(reverse[n]) == len(ref)
        s = []
        for sp in p.names:
            ids = [i for i, u in enumerate(rows) if u.speaker == sp]
            v = jiwer.process_words(
                [normalize(rows[i].text) for i in ids],
                [normalize(hyps[i]) for i in ids],
            )
            s.append(
                [
                    v.hits + v.deletions + v.substitutions,
                    v.substitutions,
                    v.deletions,
                    v.insertions,
                    round(v.wer * 100, 3),
                ]
            )
        out[n] = s
        rates[n] = p.scores(err[n])
    changes = {}
    for a, b in [("B17", "A17"), ("B73", "A73"), ("D17", "C17")]:
        if a not in names:
            continue
        ks = a[0] + b[0]
        unseen = m & np.array([all(t.word not in vocab[k] for k in ks) for t in ref])
        ma = p.scores(reverse[a])
        mb = p.scores(reverse[b])
        d: dict[str, dict] = {"reversed": {k: estimate(ma[k] - mb[k]) for k in ma}}
        changes[a + "-" + b] = d
        for label, mask in [
            ("marked", m),
            ("without_largest", m & ~dominant),
            ("unseen", unseen),
            ("seen_either", m & ~unseen),
        ]:
            sample = eight if label == "without_largest" else p
            d[label] = {
                "n": int(mask.sum()),
                "fixed": int((mask & err[b] & ~err[a]).sum()),
                "lost": int((mask & ~err[b] & err[a]).sum()),
                "delta": estimate(
                    sample.rate(mask, err[a]) - sample.rate(mask, err[b])
                ),
            }
    if "B73" in names:
        changes["mean_AB"] = {
            k: estimate(
                (
                    (rates["B17"][k] - rates["A17"][k])
                    + (rates["B73"][k] - rates["A73"][k])
                )
                / 2
            )
            for k in rates["A17"]
        }
    return {"speaker_n_sub_del_ins_wer": out, "changes": changes}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1:]), indent=2, allow_nan=False))
