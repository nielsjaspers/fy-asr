import csv
import datetime
import difflib
import hashlib
import json
import math
import random
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import jiwer
import numpy as np

from fy_asr.corpora import Utterance, read_manifest
from fy_asr.evaluate import normalize

Tag = Literal["fy", "nl", "shared", "unknown", "filler"]
Outcome = Literal["ok", "sub", "del"]
Bracket = Literal["", "switch", "overlap"]
Scoring = Literal[
    "strict",
    "one-sided Wiktionary",
    "symmetric Wiktionary",
    "one-sided reviewed",
    "symmetric reviewed",
    "symmetric language only",
]
SCORINGS: tuple[Scoring, ...] = (
    "strict",
    "one-sided Wiktionary",
    "symmetric Wiktionary",
    "one-sided reviewed",
    "symmetric reviewed",
    "symmetric language only",
)
Verdict = Literal["equivalent", "not equivalent", "unsure"]
VERDICTS: tuple[Verdict, ...] = ("equivalent", "not equivalent", "unsure")
KINDS = ("", "other language", "spelling variant", "other inflection")
ErrorKind = Literal[
    "dropped",
    "Frisian-list word",
    "Dutch-list word",
    "word in both lists",
    "word in neither list",
    "filler",
]
ERROR_KINDS: tuple[ErrorKind, ...] = (
    "dropped",
    "Frisian-list word",
    "Dutch-list word",
    "word in both lists",
    "word in neither list",
    "filler",
)

DOWNLOADS = {
    "fy_NL.dic": "https://raw.githubusercontent.com/PanderMusubi/frisian/"
    "0b07c22c42d114a99ae318ef54ea220d91bb09f1/generated/fy_NL.dic",
    "opentaal.txt": "https://raw.githubusercontent.com/OpenTaal/opentaal-wordlist/"
    "b250510dda431785f962019167d1415198ff3905/wordlist.txt",
    "fame-ud-test.conllu": "https://raw.githubusercontent.com/UniversalDependencies/"
    "UD_Frisian_Dutch-Fame/bbe4404bec1376bd2c2a29d4f213f82d3af80242/qfn_fame-ud-test.conllu",
}
WIKTIONARY = {
    "kaikki-fy.jsonl": "https://kaikki.org/dictionary/West%20Frisian/kaikki.org-dictionary-WestFrisian.jsonl",
    "kaikki-nl.jsonl": "https://kaikki.org/dictionary/Dutch/kaikki.org-dictionary-Dutch.jsonl",
}
TABLE_ROWS = {"auxiliary", "table-tags", "inflection-template"}
LEMMA_HOPS = 3
FILLERS = {"uh", "oh", "oei", "hé", "hè", "hm", "oké", "okee", "ah", "eh", "au"}
FRISIAN = {"at", "dienen", "jim", "koenen", "krijst", "krijt", "must", "mut", "wienen"}
SAME_IN_BOTH = {
    "achter",
    "achterkant",
    "arts",
    "bloedbaan",
    "dik",
    "dikke",
    "dikker",
    "down",
    "facebook",
    "goh",
    "hbo",
    "heup",
    "ibuprofen",
    "ider",
    "leve",
    "melanoom",
    "niks",
    "pus",
    "sonder",
    "sowieso",
    "stockholm",
    "study",
    "tinga",
    "vries",
    "wageningen",
}
BOOTSTRAP = 2000
SIMILAR_SPELLING = 0.67


def download(raw: Path, files: dict[str, str] = DOWNLOADS) -> dict[str, Path]:
    raw.mkdir(parents=True, exist_ok=True)
    paths = {name: raw / name for name in files}
    for name, url in files.items():
        if not paths[name].exists():
            urllib.request.urlretrieve(url, paths[name])
    return paths


def _words(entries: Iterable[str]) -> set[str]:
    words = (normalize(entry).split() for entry in entries)
    return {w[0] for w in words if len(w) == 1}


@dataclass(frozen=True)
class Tagger:
    frisian: frozenset[str]
    dutch: frozenset[str]

    @classmethod
    def load(cls, raw: Path) -> "Tagger":
        paths = download(raw)
        dic = paths["fy_NL.dic"].read_text(encoding="utf-8").splitlines()[1:]
        fy = _words(line.split("/")[0] for line in dic) | FRISIAN
        nl = _words(paths["opentaal.txt"].read_text(encoding="utf-8").splitlines())
        return cls(frozenset(fy | SAME_IN_BOTH), frozenset(nl - FRISIAN | SAME_IN_BOTH))

    def tag(self, word: str) -> Tag:
        if word in FILLERS:
            return "filler"
        fy, nl = word in self.frisian, word in self.dutch
        if fy and nl:
            return "shared"
        return "fy" if fy else "nl" if nl else "unknown"


@dataclass(frozen=True)
class Token:
    unit: str
    speaker: str
    item: int
    segment: int
    position: int
    word: str
    tag: Tag
    bracket: Bracket
    outcome: Outcome
    hyp: str


def _brackets(u: Utterance, tagger: Tagger) -> tuple[list[str], list[Bracket]]:
    """Normalized words, with bracketed spans split into code-switches and possible overlap.

    Brackets also mark speech overlapped by noise or the interviewer (corpus paper,
    section 3.2). A span with a Frisian word and no Dutch word is taken as overlap.
    """
    words: list[str] = []
    span: list[int] = []
    for i, word in enumerate(u.text.split()):
        pieces = normalize(word).split()
        words += pieces
        span += [i if i in u.bracketed else -1] * len(pieces)
    assert words == normalize(u.text).split()
    start = list(span)
    for i in range(1, len(span)):
        if span[i] >= 0 and span[i - 1] >= 0 and span[i] - span[i - 1] <= 1:
            start[i] = start[i - 1]
    tags = [tagger.tag(w) for w in words]
    kind: dict[int, Bracket] = {}
    for s in set(start) - {-1}:
        span_tags = {t for t, k in zip(tags, start) if k == s}
        kind[s] = "overlap" if "fy" in span_tags and "nl" not in span_tags else "switch"
    return words, [kind.get(s, "") for s in start]


def _sentences(u: Utterance) -> list[int]:
    """Sentence index of each normalized word, from the punctuation of the reference.

    An ellipsis followed by a lowercase word is a hesitation inside the sentence.
    """
    words = u.text.split()
    index: list[int] = []
    sentence = 0
    for i, word in enumerate(words):
        index += [sentence] * len(normalize(word).split())
        end = re.search(r"[.?!][\"')]*$", word)
        pause = re.search(r"(\.\.\.|…)[\"')]*$", word)
        follows = next((w for w in words[i + 1 :] if normalize(w)), "")
        if end and not (pause and follows[:1].islower()):
            sentence += 1
    return index


def tokens(
    utterances: Sequence[Utterance],
    hypotheses: Sequence[str],
    tagger: Tagger,
    sentences: bool = False,
) -> list[Token]:
    """Reference words with their alignment outcome.

    With `sentences`, each reference sentence is its own segment; otherwise each
    item is one segment.
    """
    out: list[Token] = []
    for item, (u, hyp) in enumerate(zip(utterances, hypotheses)):
        ref, brackets = _brackets(u, tagger)
        segments = _sentences(u) if sentences else [0] * len(ref)
        if not ref:
            continue
        hyp_words = normalize(hyp).split()
        outcome: list[tuple[Outcome, str]] = [("ok", "")] * len(ref)
        for chunk in jiwer.process_words(
            " ".join(ref), " ".join(hyp_words) or ""
        ).alignments[0]:
            if chunk.type in ("equal", "insert"):
                continue
            for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
                if chunk.type == "delete":
                    outcome[k] = ("del", "")
                else:
                    outcome[k] = (
                        "sub",
                        hyp_words[chunk.hyp_start_idx + k - chunk.ref_start_idx],
                    )
        unit = u.recording or u.audio
        out += [
            Token(unit, u.speaker, item, seg, k, w, tagger.tag(w), b, o, h)
            for k, (w, b, seg, (o, h)) in enumerate(
                zip(ref, brackets, segments, outcome)
            )
        ]
    return out


def _key(audio: str) -> str:
    return unicodedata.normalize("NFC", str(Path(audio).resolve()))


def load_predictions(
    manifest: Path,
    predictions: Path,
    sources: set[str] | None,
    drop_speakers: set[str] | None = None,
) -> tuple[list[Utterance], list[str]]:
    rows = map(json.loads, predictions.read_text(encoding="utf-8").splitlines())
    hyp = {_key(row["audio"]): row["hyp"] for row in rows}
    utterances = [
        u
        for u in read_manifest(manifest)
        if (sources is None or u.source in sources)
        and u.speaker not in (drop_speakers or set())
        and _key(u.audio) in hyp
    ]
    if not utterances:
        raise SystemExit(f"no item in {predictions} matches {manifest}")
    return utterances, [hyp[_key(u.audio)] for u in utterances]


def training_counts(train: Path) -> Counter[str]:
    return Counter(w for u in read_manifest(train) for w in normalize(u.text).split())


def _cell(word: str, counts: Counter[str]) -> int:
    """Training frequency (0, 1-9, 10-99, 100-999, 1000+) by length (1-3, 4-6, ... 13+)."""
    freq = min(4, int(math.log10(counts[word])) + 1) if counts[word] else 0
    return 5 * freq + min(4, (len(word) - 1) // 3)


@dataclass(frozen=True)
class Rate:
    rate: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        if math.isnan(self.rate):
            return f"   n/a n={self.n}"
        return f"{self.rate:6.1%} [{self.low:5.1%}, {self.high:5.1%}] n={self.n}"


@dataclass(frozen=True)
class Diff:
    diff: float
    low: float
    high: float

    def __str__(self) -> str:
        if math.isnan(self.diff):
            return "  n/a"
        return f"{self.diff * 100:+5.1f} pt [{self.low * 100:+5.1f}, {self.high * 100:+5.1f}]"


def _interval(boot: np.ndarray) -> tuple[float, float]:
    """95% percentile interval over the draws where the statistic is defined."""
    defined = boot[np.isfinite(boot)]
    if not defined.size:
        return math.nan, math.nan
    low, high = np.percentile(defined, [2.5, 97.5])
    return float(low), float(high)


class Bootstrap:
    """Error rates with 95% intervals from resampling whole units (recordings or speakers)."""

    def __init__(self, toks: Sequence[Token], seed: int = 0) -> None:
        self.units = sorted({t.unit for t in toks})
        index = {u: i for i, u in enumerate(self.units)}
        self.wrong = np.array([t.outcome != "ok" for t in toks])
        self.unit_of = np.array([index[t.unit] for t in toks])
        rng = np.random.default_rng(seed)
        self.draws = np.stack(
            [
                np.bincount(
                    rng.integers(0, len(self.units), len(self.units)),
                    minlength=len(self.units),
                )
                for _ in range(BOOTSTRAP)
            ]
        )

    def _sums(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
        n_unit = np.bincount(self.unit_of[mask], minlength=len(self.units))
        e_unit = np.bincount(self.unit_of[mask & self.wrong], minlength=len(self.units))
        return (
            self.draws @ n_unit,
            self.draws @ e_unit,
            int(n_unit.sum()),
            int(e_unit.sum()),
        )

    def rate(self, mask: np.ndarray) -> tuple[Rate, np.ndarray]:
        n, e, n0, e0 = self._sums(mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = e / n
        return Rate(e0 / n0 if n0 else math.nan, *_interval(boot), n0), boot

    def standardized(
        self, target: np.ndarray, other: np.ndarray, cells: np.ndarray
    ) -> tuple[Rate, Rate, Diff, float] | None:
        """Rates on `target` and `other` tokens, with `other` reweighted to the cell mix of `target`.

        Each draw compares both groups on the cells where both have words in that
        draw, with the cell mix of `target` in that draw.
        """
        shared = [c for c in np.unique(cells[target]) if (other & (cells == c)).any()]
        if not shared:
            return None
        covered = target & np.isin(cells, shared)
        t_rate, _ = self.rate(covered)
        t_n0 = np.array([(covered & (cells == c)).sum() for c in shared])
        t_sums = [self._sums(covered & (cells == c)) for c in shared]
        t_n = np.stack([n for n, _, _, _ in t_sums], axis=1)
        t_e = np.stack([e for _, e, _, _ in t_sums], axis=1)
        parts = [self.rate(other & (cells == c)) for c in shared]
        o_value = float(np.dot(t_n0 / t_n0.sum(), [r.rate for r, _ in parts]))
        o_cells = np.stack([b for _, b in parts], axis=1)
        both = ~np.isnan(o_cells) & (t_n > 0)
        weights = np.where(both, t_n, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            t_boot = np.where(both, t_e, 0).sum(axis=1) / weights.sum(axis=1)
            o_boot = (weights * np.nan_to_num(o_cells)).sum(axis=1) / weights.sum(
                axis=1
            )
        o_rate = Rate(o_value, *_interval(o_boot), sum(r.n for r, _ in parts))
        t_rate = Rate(t_rate.rate, *_interval(t_boot), t_rate.n)
        d = Diff(t_rate.rate - o_value, *_interval(t_boot - o_boot))
        return t_rate, o_rate, d, covered.sum() / target.sum()


def diff(a: tuple[Rate, np.ndarray], b: tuple[Rate, np.ndarray]) -> Diff:
    return Diff(a[0].rate - b[0].rate, *_interval(a[1] - b[1]))


def error_kind(token: Token, tagger: Tagger) -> ErrorKind:
    if token.outcome == "del":
        return "dropped"
    kinds: dict[Tag, ErrorKind] = {
        "fy": "Frisian-list word",
        "nl": "Dutch-list word",
        "shared": "word in both lists",
        "unknown": "word in neither list",
        "filler": "filler",
    }
    return kinds[tagger.tag(token.hyp)]


def _gloss_index(path: Path) -> dict[str, frozenset[str]]:
    """English gloss phrases per word form, from a Wiktionary extract of kaikki.org.

    Inflected forms get the glosses of their lemma: explicit "form of" links are
    followed from the word itself, inflection tables only one step, because entries
    with the same spelling are merged and would chain unrelated words. Pronoun and
    article tables are not followed, because their case forms share all glosses.
    """
    glosses: dict[str, set[str]] = defaultdict(set)
    tables: dict[str, set[str]] = defaultdict(set)
    links: dict[str, set[str]] = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("pos") in ("name", "character", "prefix", "suffix"):
            continue
        word = normalize(entry["word"])
        tables[word].add(word)
        if entry.get("pos") not in ("pron", "det", "article"):
            for form in entry.get("forms", []):
                if set(form.get("tags", [])) & TABLE_ROWS:
                    continue
                if (f := normalize(form.get("form", ""))) and " " not in f:
                    tables[f].add(word)
        for sense in entry.get("senses", []):
            targets = sense.get("form_of", []) + sense.get("alt_of", [])
            links[word] |= {normalize(t["word"]) for t in targets}
            if targets:
                continue
            for gloss in sense.get("glosses", []):
                gloss = re.sub(r"\([^)]*\)", "", gloss.lower())
                for phrase in re.split(r"[;,]", gloss):
                    phrase = re.sub(r"^(to|a|an|the) ", "", phrase.strip(" .!?"))
                    if phrase and len(phrase.split()) <= 3:
                        glosses[word].add(phrase)
    index: dict[str, frozenset[str]] = {}
    for word in tables.keys() | links.keys():
        chain, frontier = {word}, {word}
        for _ in range(LEMMA_HOPS):
            frontier = set().union(*(links.get(h, set()) for h in frontier)) - chain
            chain |= frontier
        heads = chain | tables.get(word, set())
        phrases = set().union(*(glosses.get(h, set()) for h in heads))
        if phrases:
            index[word] = frozenset(phrases)
    return index


def _version(path: Path) -> str:
    """The extracts on kaikki.org change weekly, so record which copy was used."""
    day = datetime.date.fromtimestamp(path.stat().st_mtime)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{path.name}: file date {day}, sha256 {digest}"


@dataclass(frozen=True)
class Glosses:
    """Approximate translation check: do the English glosses of two words overlap?"""

    dutch: dict[str, frozenset[str]]
    frisian: dict[str, frozenset[str]]
    versions: tuple[str, ...] = ()

    @classmethod
    def load(cls, raw: Path) -> "Glosses":
        paths = download(raw, WIKTIONARY)
        return cls(
            _gloss_index(paths["kaikki-nl.jsonl"]),
            _gloss_index(paths["kaikki-fy.jsonl"]),
            tuple(_version(path) for path in paths.values()),
        )

    def same_word(self, reference: str, output: str) -> bool | None:
        """Glosses overlap with either word read as Dutch or Frisian; None when either
        word has no glosses."""
        ref = self.dutch.get(reference, frozenset()) | self.frisian.get(
            reference, frozenset()
        )
        out = self.dutch.get(output, frozenset()) | self.frisian.get(
            output, frozenset()
        )
        if not ref or not out:
            return None
        return bool(ref & out)

    def translation(self, dutch: str, frisian: str) -> bool | None:
        """None when either word has no glosses."""
        if dutch not in self.dutch or frisian not in self.frisian:
            return None
        return bool(self.dutch[dutch] & self.frisian[frisian])


def error_kinds(
    toks: Iterable[Token], tagger: Tagger
) -> dict[ErrorKind, Counter[tuple[str, str]]]:
    kinds: dict[ErrorKind, Counter[tuple[str, str]]] = defaultdict(Counter)
    for t in toks:
        if t.outcome != "ok":
            kinds[error_kind(t, tagger)][(t.word, t.hyp)] += 1
    return kinds


def _matched(
    result: tuple[Rate, Rate, Diff, float] | None, target: str, other: str
) -> str:
    if result is None:
        return "n/a (no words with the same frequency and length)"
    t, o, d, coverage = result
    return (
        f"{target} {t.rate:.1%}, {other} {o.rate:.1%}, difference {d} "
        f"({coverage:.0%} of {target} words)"
    )


def same_utterance(toks: Sequence[Token], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tokens of the segments that contain words of both groups."""
    keys = [(t.item, t.segment) for t in toks]
    both = {k for k, x in zip(keys, a) if x} & {k for k, x in zip(keys, b) if x}
    return np.array([k in both for k in keys], dtype=bool)


def _compare(
    boot: Bootstrap,
    a: np.ndarray,
    b: np.ndarray,
    cells: np.ndarray,
    names: tuple[str, str],
) -> list[str]:
    ra, rb = boot.rate(a), boot.rate(b)
    return [
        f"    {names[0]:<13} {ra[0]}",
        f"    {names[1]:<13} {rb[0]}",
        f"    difference    {diff(ra, rb)}",
        "    matched       " + _matched(boot.standardized(a, b, cells), *names),
    ]


def _gap(wrong: np.ndarray, a: np.ndarray, b: np.ndarray, cells: np.ndarray) -> float:
    """Point estimate of the matched difference: `b` reweighted to the cell mix of `a`."""
    shared = [c for c in np.unique(cells[a]) if (b & (cells == c)).any()]
    if not shared:
        return math.nan
    weights = np.array([(a & (cells == c)).sum() for c in shared], dtype=float)
    gaps = [
        wrong[a & (cells == c)].mean() - wrong[b & (cells == c)].mean() for c in shared
    ]
    gap = float(np.dot(weights / weights.sum(), gaps))
    return 0.0 if abs(gap) < 1e-9 else gap


def per_speaker(
    toks: Sequence[Token], a: np.ndarray, b: np.ndarray, cells: np.ndarray
) -> list[str]:
    wrong = np.array([t.outcome != "ok" for t in toks])
    speaker = np.array([t.speaker for t in toks])
    lines = [
        "  per speaker: code-switch words, code-switch error, rest error, matched gap"
    ]
    gaps = []
    for name in sorted(set(speaker)):
        mine = speaker == name
        sa, sb = a & mine, b & mine
        gap = _gap(wrong, sa, sb, cells)
        gaps.append(gap)
        switch = f"{wrong[sa].mean():6.1%}" if sa.any() else "   n/a"
        shown = "n/a" if math.isnan(gap) else f"{gap * 100:+5.1f} pt"
        lines.append(
            f"    {name:<8} {sa.sum():4d}  {switch}  {wrong[sb].mean():6.1%}  {shown}"
        )
    defined = [g for g in gaps if not math.isnan(g)]
    lines.append(
        f"    matched gap above 0 for {sum(g > 0 for g in defined)} of {len(defined)} speakers"
    )
    return lines


def dutch_side(token: Token) -> bool:
    return token.tag == "nl" or token.bracket == "switch"


@dataclass(frozen=True)
class Review:
    verdict: Verdict
    kind: str = ""


def read_verdicts(path: Path) -> dict[tuple[str, str], Review]:
    """Pair verdicts from a CSV; filled `native_check` and `native_kind` columns
    override `verdict` and `kind`.

    `kind` says how an equivalent output differs: "other language",
    "spelling variant" or "other inflection".
    """
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    verdicts: dict[tuple[str, str], Review] = {}
    for row in rows:
        pair = (row["reference_word"], row["output_word"])
        verdict = (row.get("native_check") or row["verdict"]).strip()
        kind = (row.get("native_kind") or row.get("kind") or "").strip()
        if verdict not in VERDICTS or kind not in KINDS:
            raise SystemExit(f"{path}: unknown verdict or kind for {pair}")
        if verdict == "equivalent" and not kind:
            raise SystemExit(f"{path}: {pair} is equivalent but has no kind")
        if pair in verdicts:
            raise SystemExit(f"{path}: {pair} appears twice")
        verdicts[pair] = Review(verdict, kind)
    return verdicts


@dataclass(frozen=True)
class Equivalence:
    """Which substitutions lenient scoring accepts as another form of the reference word.

    One-sided scoring forgives only code-switch and Dutch-list words; symmetric
    scoring applies the same evidence to every word. With Wiktionary, the one-sided
    variant needs a Frisian output whose glosses overlap those of the Dutch word,
    and the symmetric variant takes any two words whose glosses overlap. Reviewed
    variants accept the pairs judged "equivalent" in a verdict file; "symmetric
    language only" accepts only those of kind "other language".
    """

    tagger: Tagger
    glosses: Glosses
    verdicts: Mapping[tuple[str, str], Review] | None = None

    @property
    def scorings(self) -> tuple[Scoring, ...]:
        return SCORINGS if self.verdicts is not None else SCORINGS[:3]

    def accepts(self, token: Token, scoring: Scoring) -> bool:
        if scoring == "strict" or token.outcome != "sub" or token.tag == "filler":
            return False
        dutch = dutch_side(token)
        if scoring.startswith("one-sided") and not dutch:
            return False
        if scoring in ("one-sided reviewed", "symmetric reviewed"):
            review = (self.verdicts or {}).get((token.word, token.hyp))
            return review is not None and review.verdict == "equivalent"
        if scoring == "symmetric language only":
            review = (self.verdicts or {}).get((token.word, token.hyp))
            return review == Review("equivalent", "other language")
        if scoring == "one-sided Wiktionary":
            return bool(self.glosses.translation(token.word, token.hyp))
        return bool(self.glosses.same_word(token.word, token.hyp))

    def candidate(self, token: Token) -> bool:
        """Substitutions worth reviewing, by a rule that ignores the comparison group:
        overlapping glosses, a similar spelling, or words tagged as different languages."""
        if token.outcome != "sub" or token.tag == "filler":
            return False
        if self.glosses.same_word(token.word, token.hyp):
            return True
        if {token.tag, self.tagger.tag(token.hyp)} == {"fy", "nl"}:
            return True
        similar = difflib.SequenceMatcher(None, token.word, token.hyp).ratio()
        return similar >= SIMILAR_SPELLING

    def rescore(self, toks: Sequence[Token], scoring: Scoring) -> list[Token]:
        return [
            replace(t, outcome="ok") if self.accepts(t, scoring) else t for t in toks
        ]


def lenient_lines(
    toks: Sequence[Token],
    equivalence: Equivalence,
    cells: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    names: tuple[str, str],
) -> list[str]:
    """Strict and lenient scoring side by side."""
    same = same_utterance(toks, a, b)
    speaker = np.array([t.speaker for t in toks])
    strict = np.array([t.outcome != "ok" for t in toks])
    rows: dict[str, list[str]] = defaultdict(list)
    speakers: dict[str, list[str]] = defaultdict(list)
    for scoring in equivalence.scorings:
        scored = equivalence.rescore(toks, scoring)
        wrong = np.array([t.outcome != "ok" for t in scored])
        boot = Bootstrap(scored)
        for label, mask in ((names[0], a), (names[1], b)):
            r, _ = boot.rate(mask)
            rows[f"{label} error"].append(
                f"{r.rate:6.1%} [{r.low:5.1%}, {r.high:5.1%}]"
            )
            rows[f"{label} errors accepted"].append(
                f"{(strict & ~wrong & mask).sum():6d}"
            )
        for label, mask in (("matched gap", True), ("same utterances", same)):
            result = boot.standardized(a & mask, b & mask, cells)
            rows[label].append("  n/a" if result is None else str(result[2]))
        gaps = {
            name: _gap(wrong, a & (speaker == name), b & (speaker == name), cells)
            for name in sorted(set(speaker))
        }
        defined = [g for g in gaps.values() if not math.isnan(g)]
        rows["speakers above 0"].append(
            f"{sum(g > 0 for g in defined):6d} of {len(defined)}"
        )
        for name, gap in gaps.items():
            shown = "   n/a" if math.isnan(gap) else f"{gap * 100:+5.1f} pt"
            speakers[f"{name} ({(a & (speaker == name)).sum()})"].append(shown)
    lines = [
        f"  {names[0]} against {names[1]}, strict and lenient scoring",
        f"    {'':<26}" + "".join(f"{s:<26}" for s in equivalence.scorings),
    ]
    lines += [f"    {k:<26}" + "".join(f"{c:<26}" for c in v) for k, v in rows.items()]
    if equivalence.verdicts is not None:
        subs = np.array([t.outcome == "sub" and t.tag != "filler" for t in toks])
        known = np.array([(t.word, t.hyp) in equivalence.verdicts for t in toks])
        lines.append(
            "    substitutions with a verdict: "
            + ", ".join(
                f"{label} {(subs & known & m).sum()} of {(subs & m).sum()}"
                for label, m in ((names[0], a), (names[1], b))
            )
        )
    lines.append(f"    matched gap per speaker ({names[0]} words)")
    lines += [
        f"      {k:<24}" + "".join(f"{c:<26}" for c in v) for k, v in speakers.items()
    ]
    return lines


def write_pairs(
    path: Path,
    runs: Mapping[str, tuple[Sequence[Utterance], Sequence[Token]]],
    equivalence: Equivalence,
) -> int:
    """Candidate pairs for lenient scoring, with their evidence and verdicts, for review."""
    counts: dict[str, Counter[tuple[str, str]]] = {name: Counter() for name in runs}
    sides: dict[tuple[str, str], set[str]] = defaultdict(set)
    examples: dict[tuple[str, str], str] = {}
    verdicts = equivalence.verdicts or {}
    for name, (utterances, toks) in runs.items():
        for t in toks:
            reviewed = t.outcome == "sub" and (t.word, t.hyp) in verdicts
            if equivalence.candidate(t) or reviewed:
                pair = (t.word, t.hyp)
                counts[name][pair] += 1
                sides[pair].add("Dutch" if dutch_side(t) else "rest")
                examples.setdefault(pair, _marked(utterances[t.item], t.position))
    total = sum(counts.values(), Counter())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "reference_word",
                "output_word",
                "side",
                "wiktionary_glosses_overlap",
                *(f"count {n}" for n in runs),
                "example",
                "verdict",
                "kind",
                "native_check",
                "native_kind",
            ]
        )
        for pair, _ in total.most_common():
            out.writerow(
                [
                    *pair,
                    "+".join(sorted(sides[pair])),
                    {True: "yes", False: "no", None: "not covered"}[
                        equivalence.glosses.same_word(*pair)
                    ],
                    *(c[pair] for c in counts.values()),
                    examples[pair],
                    verdicts[pair].verdict if pair in verdicts else "",
                    verdicts[pair].kind if pair in verdicts else "",
                    "",
                    "",
                ]
            )
    return len(total)


def _error_lines(
    label: str,
    group: Sequence[Token],
    tagger: Tagger,
    glosses: Glosses | None,
    examples: int,
) -> list[str]:
    """Errors by what the model wrote; with `glosses`, also Dutch words it translated."""
    wrong = [t for t in group if t.outcome != "ok"]
    kinds = error_kinds(wrong, tagger)
    lines = [f"  errors on {label}: {len(wrong)}, by what the model wrote instead"]
    for kind in ERROR_KINDS:
        pairs = kinds.get(kind, Counter())
        total = sum(pairs.values())
        shown = ", ".join(
            a if kind == "dropped" else f"{a}>{b}"
            for (a, b), _ in pairs.most_common(examples)
        )
        lines.append(
            f"    {kind:<21} {total:5d} ({total / max(len(wrong), 1):4.0%})  {shown}"
        )
    if glosses is None:
        return lines
    subs = [t for t in wrong if t.outcome == "sub"]
    checked = [(t, glosses.translation(t.word, t.hyp)) for t in subs]
    covered = [t for t, r in checked if r is not None]
    hits = Counter((t.word, t.hyp) for t, r in checked if r)
    lines.append(
        "    likely Frisian equivalent (Wiktionary glosses overlap, approximate): "
        f"{hits.total()} of {len(covered)} substitutions with both words glossed "
        f"({len(covered)} of {len(subs)} covered)  "
        + ", ".join(f"{a}>{b}" for (a, b), _ in hits.most_common(examples))
    )
    return lines


def report(
    name: str,
    toks: list[Token],
    tagger: Tagger,
    glosses: Glosses,
    counts: Counter[str],
    examples: int,
    verdicts: Mapping[tuple[str, str], Review] | None = None,
) -> list[str]:
    boot = Bootstrap(toks)
    tag = np.array([t.tag for t in toks])
    lines = [
        f"== {name}: {len(toks)} reference words, {len(boot.units)} resampling units"
    ]
    for k in ("fy", "shared", "nl", "unknown", "filler"):
        lines.append(f"  word-list tag {k:<8} {boot.rate(tag == k)[0]}")
    cells = np.array([_cell(t.word, counts) for t in toks])
    comparisons = [
        (
            "Dutch-list words (Dutch-origin, not gold switches) against Frisian-list words",
            tag == "nl",
            tag == "fy",
            ("Dutch-list", "Frisian-list"),
        )
    ]
    if any(t.bracket for t in toks):
        bracket = np.array([t.bracket for t in toks])
        words = tag != "filler"
        comparisons.append(
            (
                "code-switches marked by the transcribers against other words",
                (bracket == "switch") & words,
                (bracket == "") & words,
                ("code-switch", "rest"),
            )
        )
    for title, a, b, names in comparisons:
        same = same_utterance(toks, a, b)
        segments = len({(t.item, t.segment) for t, x in zip(toks, same) if x})
        lines.append(f"  {title}, all utterances:")
        lines += _compare(boot, a, b, cells, names)
        lines.append(f"  same, only the {segments} utterances that contain both:")
        lines += _compare(boot, a & same, b & same, cells, names)
        if names[0] == "code-switch":
            lines += per_speaker(toks, a, b, cells)
        lines += lenient_lines(
            toks, Equivalence(tagger, glosses, verdicts), cells, a, b, names
        )
    groups = [(f"{names[0]} words", a, True) for _, a, _, names in comparisons]
    groups += [("Frisian-list words", tag == "fy", False)]
    if len(comparisons) > 1:
        groups += [("rest words", comparisons[1][2], False)]
    for label, mask, dutch in groups:
        group = [t for t, x in zip(toks, mask) if x]
        lines += _error_lines(
            label, group, tagger, glosses if dutch else None, examples
        )
    return lines


def _marked(u: Utterance, position: int) -> str:
    """The reference with `[...]` around code-switches and `{...}` around the word at
    normalized `position`."""
    words = u.text.split()
    starts = np.cumsum([0] + [len(normalize(w).split()) for w in words])
    focus = int(np.searchsorted(starts, position, side="right")) - 1
    return " ".join(
        ("[" if i in u.bracketed and i - 1 not in u.bracketed else "")
        + ("{" + w + "}" if i == focus else w)
        + ("]" if i in u.bracketed and i + 1 not in u.bracketed else "")
        for i, w in enumerate(words)
    )


def sample_switch_errors(
    utterances: Sequence[Utterance],
    hypotheses: Sequence[str],
    toks: Sequence[Token],
    tagger: Tagger,
    glosses: Glosses,
    path: Path,
    n: int,
    seed: int,
) -> int:
    """Write a random sample of errors on bracketed code-switch words for labeling by hand."""
    errors = [
        t
        for t in toks
        if t.bracket == "switch" and t.tag != "filler" and t.outcome != "ok"
    ]
    picked = sorted(
        random.Random(seed).sample(errors, min(n, len(errors))),
        key=lambda t: (t.item, t.position),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "speaker",
                "reference",
                "output",
                "switch_word",
                "output_word",
                "kind",
                "likely_frisian_equivalent",
                "native_check",
            ]
        )
        for t in picked:
            u = utterances[t.item]
            equivalent = glosses.translation(t.word, t.hyp) if t.hyp else None
            out.writerow(
                [
                    u.speaker,
                    _marked(u, t.position),
                    hypotheses[t.item],
                    t.word,
                    t.hyp,
                    error_kind(t, tagger),
                    {True: "yes", False: "no", None: "not covered"}[equivalent],
                    "",
                ]
            )
    return len(picked)


def tagger_check(tagger: Tagger, conllu: Path) -> list[str]:
    """Tagger against the gold language labels of the UD Frisian-Dutch FAME treebank."""
    pairs: Counter[tuple[str, Tag]] = Counter()
    confused: Counter[tuple[str, str]] = Counter()
    for line in conllu.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) != 10 or not cols[0].isdigit() or cols[3] in ("PROPN", "PUNCT"):
            continue
        gold = next((f[5:] for f in cols[9].split("|") if f.startswith("Lang=")), "")
        words = normalize(cols[1]).split()
        if gold not in ("fy", "nl") or len(words) != 1:
            continue
        pred = tagger.tag(words[0])
        pairs[(gold, pred)] += 1
        if {gold, pred} == {"fy", "nl"}:
            confused[(gold, words[0])] += 1
    lines = []
    for gold in ("fy", "nl"):
        total = sum(n for (g, _), n in pairs.items() if g == gold)
        shares = ", ".join(
            f"{p} {pairs[(gold, p)] / total:.1%}"
            for p in ("fy", "nl", "shared", "unknown", "filler")
        )
        lines.append(f"gold {gold} ({total} words): tagged {shares}")
    tp, fp = pairs[("nl", "nl")], pairs[("fy", "nl")]
    nl_total = sum(n for (g, _), n in pairs.items() if g == "nl")
    lines.append(f"tag nl: precision {tp / (tp + fp):.1%}, recall {tp / nl_total:.1%}")
    lines.append(
        "most frequent confusions: "
        + ", ".join(f"{w} (gold {g}, {n}x)" for (g, w), n in confused.most_common(15))
    )
    return lines


def most_frequent(
    utterances: Sequence[Utterance], tagger: Tagger, tag: Tag, top: int
) -> str:
    words = Counter(
        w for u in utterances for w in normalize(u.text).split() if tagger.tag(w) == tag
    )
    return ", ".join(f"{w} {n}" for w, n in words.most_common(top))


def bracket_agreement(toks: Sequence[Token]) -> list[str]:
    words = [t for t in toks if t.tag != "filler"]
    switched = [t for t in words if t.bracket == "switch"]
    overlap = [t for t in words if t.bracket == "overlap"]
    tagged = [t for t in words if t.tag == "nl"]
    hits = sum(t.bracket == "switch" for t in tagged)

    def share(n: int, total: int) -> str:
        return f"{n / total:.1%} ({n}/{total})" if total else "n/a"

    return [
        (
            f"bracketed words: {len(switched)} code-switch, "
            f"{len(overlap)} possible overlap ({', '.join(t.word for t in overlap)})"
        ),
        (
            f"tag nl against code-switch brackets: "
            f"precision {share(hits, len(tagged))}, "
            f"recall {share(hits, len(switched))}"
        ),
        "code-switch words by tag: "
        + ", ".join(
            f"{k} {n}" for k, n in Counter(t.tag for t in switched).most_common()
        ),
        "tagged nl outside brackets: "
        + ", ".join(
            f"{w} {n}"
            for w, n in Counter(t.word for t in tagged if not t.bracket).most_common(25)
        ),
    ]


def write_exceptions(
    path: Path, manifests: Mapping[str, Sequence[Utterance]], tagger: Tagger, top: int
) -> int:
    """The hand-made word decisions and the most frequent Dutch-tagged words, for review."""
    counts = {
        name: Counter(w for u in rows for w in normalize(u.text).split())
        for name, rows in manifests.items()
    }
    decisions: dict[str, tuple[str, str]] = {
        **{w: ("Frisian", "hand list FRISIAN") for w in sorted(FRISIAN)},
        **{w: ("same in both", "hand list SAME_IN_BOTH") for w in sorted(SAME_IN_BOTH)},
    }
    for name, words in counts.items():
        frequent = [w for w, _ in words.most_common() if tagger.tag(w) == "nl"][:top]
        for w in frequent:
            decisions.setdefault(w, ("Dutch", f"top {top} Dutch-tagged in {name}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "word",
                "decision",
                "source",
                *(f"count {n}" for n in counts),
                "native_check",
            ]
        )
        for w, (decision, source) in decisions.items():
            out.writerow([w, decision, source, *(c[w] for c in counts.values()), ""])
    return len(decisions)
