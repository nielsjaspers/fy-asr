import numpy as np


def estimate(values):
    values = np.asarray(values) * 100
    if not np.isfinite(values[0]):
        return None
    return [
        round(float(x), 3)
        for x in [values[0], *np.nanpercentile(values[1:], [2.5, 97.5])]
    ]


class Paired:
    def __init__(self, speakers, cells, marked, rest):
        self.names, self.s = np.unique(speakers, return_inverse=True)
        assert len(self.names) == 9
        self.cells = cells
        self.marked = marked
        self.rest = rest
        self.draws = np.vstack(
            [np.ones(9), np.random.default_rng(2026).multinomial(9, [1 / 9] * 9, 10000)]
        )
        self.m = self.counts(marked)
        self.r = self.counts(rest)
        self.weights = np.where(self.r > 0, self.m, 0)
        self.n = self.weights.sum(axis=1)

    def counts(self, mask):
        table = np.bincount(
            self.s[mask] * 25 + self.cells[mask], minlength=225
        ).reshape(9, 25)
        return self.draws @ table

    def rate(self, mask, wrong):
        n = self.draws @ np.bincount(self.s[mask], minlength=9)
        e = self.draws @ np.bincount(self.s[mask & wrong], minlength=9)
        return np.divide(e, n, out=np.full_like(e, np.nan), where=n > 0)

    def scores(self, wrong):
        m = self.counts(self.marked & wrong)
        r = self.counts(self.rest & wrong)
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(self.r > 0, m, 0).sum(axis=1) / self.n
            other = (
                self.weights
                * np.divide(r, self.r, out=np.zeros_like(r), where=self.r > 0)
            ).sum(axis=1) / self.n
        return {
            "marked": self.rate(self.marked, wrong),
            "rest": self.rate(self.rest, wrong),
            "matched_marked": target,
            "matched_rest": other,
            "gap": target - other,
        }
