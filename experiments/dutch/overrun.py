import json
import sys

from report import load, normalize, score, tests


def check(names):
    result = {}
    for k, us in tests().items():
        h = {n: load(n, k, us)[0] for n in names if n != "base" or k.startswith("nl_")}
        refs = [u.text for u in us]
        lengths = [len(normalize(t).split()) for t in refs]
        extra = {
            n: [len(normalize(t).split()) - lengths[i] for i, t in enumerate(ts)]
            for n, ts in h.items()
        }
        keep = [i for i in range(len(us)) if all(x[i] <= 30 for x in extra.values())]
        result[k] = {"excluded": len(us) - len(keep), "models": {}}
        for n, x in extra.items():
            trimmed = score([refs[i] for i in keep], [h[n][i] for i in keep])
            result[k]["models"][n] = {
                "utterances": sum(y > 30 for y in x),
                "excess_words": sum(y for y in x if y > 30),
                "common_subset_wer": round(100 * trimmed.wer, 3),
            }
    return result


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1:]), indent=2))
