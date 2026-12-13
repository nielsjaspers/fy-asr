import json
from pathlib import Path

import jiwer
import numpy as np
from measure import signature
from paired import Paired, estimate
from paths import datasets, models, root, sha

from fy_asr import codeswitch as cs
from fy_asr.evaluate import normalize, score


def read(name, k, us, beams, digest):
    data = json.loads((root / "predictions" / name / f"{k}-{beams}.json").read_text())
    assert data["sha"] == signature(us, digest, k, beams)
    assert len(data["items"]) == len(us)
    return [data["items"][str(i)] for i in range(len(us))]


def recognize(us, items, units):
    ref = [normalize(u.text) for u in us]
    clusters, idx = np.unique(units, return_inverse=True)
    n = len(clusters)
    draws = np.vstack(
        [np.ones(n), np.random.default_rng(785).multinomial(n, [1 / n] * n, 5000)]
    )
    out: dict[str, int | dict | list | None] = {"items": len(us), "groups": n}
    rates = {}
    excess = {}
    hs = {}
    scores: dict[str, dict] = {}
    for name, rows in items.items():
        hyp = hs[name] = [normalize(r["text"]) for r in rows]
        s = score(ref, hyp)
        by_group = []
        for g in range(n):
            ids = np.flatnonzero(idx == g)
            v = jiwer.process_words([ref[i] for i in ids], [hyp[i] for i in ids])
            by_group.append(
                [
                    v.hits + v.substitutions + v.deletions,
                    v.substitutions,
                    v.deletions,
                    v.insertions,
                ]
            )
        values = np.array(by_group)
        sampled = draws @ values
        rates[name] = sampled[:, 1:].sum(1) / sampled[:, 0]
        assert abs(s.wer - rates[name][0]) < 1e-10
        excess[name] = np.array(
            [len(h.split()) - len(t.split()) for h, t in zip(hyp, ref, strict=True)]
        )
        high = excess[name] > 30
        scores[name] = {
            "wer": round(100 * s.wer, 4),
            "cer": round(100 * s.cer, 4),
            "n_sub_del_ins": values.sum(0).tolist(),
            "excess30": [int(high.sum()), int(excess[name][high].sum())],
        }
        if n < 50:
            scores[name]["group_counts"] = by_group
        if "cues" in rows[0]:
            cues = [c for row in rows for c in row["cues"]]
            durations = (
                np.array(
                    [round(c["end"] * 1000) - round(c["start"] * 1000) for c in cues]
                )
                / 1000
            )
            chars = np.array([len(" ".join(c["lines"])) for c in cues])
            scores[name]["subtitle"] = {
                "cues": len(cues),
                "under_1s": int((durations < 1).sum()),
                "nonpositive": int((durations <= 0).sum()),
                "over_20cps": int((chars > 20 * durations).sum()),
                "over_42": sum(any(len(l) > 42 for l in c["lines"]) for c in cues),
                "sentence_end": sum(
                    c["lines"][-1].endswith((".", "!", "?")) for c in cues
                ),
            }
    keep = np.flatnonzero((excess["published"] <= 30) & (excess["dutch"] <= 30))
    out["excluded"] = len(us) - len(keep)
    if len(keep) and len(keep) < len(us):
        for name, h in hs.items():
            scores[name]["trimmed_wer"] = round(
                100 * jiwer.wer([ref[i] for i in keep], [h[i] for i in keep]), 4
            )
    out.update(scores)
    out["paired_wer"] = estimate(rates["dutch"] - rates["published"])
    return out


def switches(us, items):
    raw = Path("data/raw/wordlists")
    tag = cs.Tagger.load(raw)
    gloss = cs.Glosses.load(raw)
    eq = cs.Equivalence(tag, gloss)
    original = cs.training_counts(Path("data/prepared/train.jsonl"))
    vocab = cs.training_counts(root / "vox.jsonl")
    ref = cs.tokens(us, [""] * len(us), tag)
    m = np.array([t.bracket == "switch" and t.tag != "filler" for t in ref])
    r = np.array([not t.bracket and t.tag != "filler" for t in ref])
    fy = r & np.array([t.tag == "fy" for t in ref])
    cells = np.array([cs._cell(t.word, original) for t in ref])
    p = Paired([t.speaker for t in ref], cells, m, r)
    assert p.n[0] == m.sum() == 265
    groups = {
        "marked": m,
        "rest": r,
        "fy": fy,
        "unseen": m & np.array([not vocab[t.word] for t in ref]),
        "seen": m & np.array([bool(vocab[t.word]) for t in ref]),
    }
    out = {
        "denominators": {k: int(mask.sum()) for k, mask in groups.items()},
        "speaker_n": np.bincount(p.s[m]).tolist(),
    }
    boot = {}
    errors = {}
    for name, rows in items.items():
        ts = cs.tokens(us, [x["text"] for x in rows], tag)
        assert all(
            (a.item, a.position, a.word, a.tag, a.bracket)
            == (b.item, b.position, b.word, b.tag, b.bracket)
            for a, b in zip(ts, ref, strict=True)
        )
        sub = np.array([t.outcome == "sub" for t in ts])
        result = out[name] = {}
        stats = boot[name] = {}
        for rule in (
            "strict",
            "symmetric Wiktionary",
        ):
            err = np.array([t.outcome != "ok" and not eq.accepts(t, rule) for t in ts])
            rec = result[rule] = {
                "errors": {k: int((err & mask).sum()) for k, mask in groups.items()},
                "speaker_errors": np.bincount(p.s[m & err], minlength=9).tolist(),
            }
            v = stats[rule] = p.scores(err)
            if rule == "strict":
                errors[name] = err
                for k in ("seen", "unseen"):
                    v[k] = p.rate(groups[k], err)
                v["deletions"] = p.rate(m, err & ~sub)
                rec["directions"] = {}
                output = np.array([tag.tag(t.hyp) for t in ts])
                for k, mask, lang in [
                    ("marked_to_fy", m, "fy"),
                    ("fy_to_nl", fy, "nl"),
                ]:
                    change = sub & (output == lang)
                    evidence = np.array(
                        [
                            bool(
                                gloss.translation(t.word, t.hyp)
                                if lang == "fy"
                                else gloss.translation(t.hyp, t.word)
                            )
                            for t in ts
                        ]
                    )
                    rec["directions"][k] = [
                        int((mask & change).sum()),
                        int((mask & change & evidence).sum()),
                    ]
                    v[k] = p.rate(mask, change)
                    v[k + "_gloss"] = p.rate(mask, change & evidence)
            rec["rates"] = {k: estimate(x) for k, x in v.items()}
    out["changes"] = {
        rule: {k: estimate(v - boot["published"][rule][k]) for k, v in vals.items()}
        for rule, vals in boot["dutch"].items()
    }
    a = errors["published"]
    b = errors["dutch"]
    out["strict_fixed_lost"] = {
        k: [int((mask & a & ~b).sum()), int((mask & ~a & b).sum())]
        for k, mask in groups.items()
    }
    out["omit_one"] = []
    for i in range(9):
        keep = p.s != i
        out["omit_one"].append(
            [
                round(100 * float(b[m & keep].mean() - a[m & keep].mean()), 3),
                round(
                    100
                    * (
                        cs._gap(b, m & keep, r & keep, cells)
                        - cs._gap(a, m & keep, r & keep, cells)
                    ),
                    3,
                ),
            ]
        )
    return out


def main():
    sets = datasets()
    ids = {Path(u.audio).name: u.speaker for u in sets["long"]}
    hashes = {n: sha(d / "model.safetensors") for n, d in models.items()}
    assert len(set(hashes.values())) == 2
    out: dict[str, dict] = {"weights": hashes}
    for k, us in sets.items():
        units = [ids[u.recording] if k == "fris" else u.speaker for u in us]
        for beam in [1, 5] if k == "long" else [1]:
            items = {n: read(n, k, us, beam, h) for n, h in hashes.items()}
            out[f"{k}_{beam}"] = recognize(us, items, units)
            if k == "bhc":
                out["switches"] = switches(us, items)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
