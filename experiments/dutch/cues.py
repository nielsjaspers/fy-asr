import json
import re
from collections import Counter

import jiwer
from paths import datasets, models, root

from fy_asr.evaluate import normalize

refs = [normalize(u.text) for u in datasets()["long"]]
out = {}
for n in models:
    folder = root / "predictions" / n
    for b in (1, 5):
        rows = json.loads((folder / f"long-{b}.json").read_text())["items"]
        totals = Counter()
        for i, t in enumerate(refs):
            r = rows[str(i)]
            h = normalize(r["text"])
            blocks = (folder / f"long-{b}-{i}.srt").read_text().strip().split("\n\n")
            assert len(blocks) == len(r["cues"])
            for block, c in zip(blocks, r["cues"], strict=True):
                assert block.splitlines()[2:] == c["lines"]
            totals["cues"] += len(blocks)
            totals["max_word"] = max(totals["max_word"], max(map(len, h.split())))
            totals["max_repeat"] = max(
                totals["max_repeat"],
                max(
                    (len(x[0]) for x in re.finditer(r"(.{1,30}?)\1{2,}", h)), default=1
                ),
            )
            v = jiwer.process_characters(t, h)
            totals.update(
                {
                    "chars": len(t),
                    "ins": v.insertions,
                    "sub": v.substitutions,
                    "delete": v.deletions,
                }
            )
        out[f"{n}_{b}"] = totals
print(json.dumps(out, indent=2))
