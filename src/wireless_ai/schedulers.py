import numpy as np


def _inputs(eligible, predicted_bits, n):
    mask = np.asarray(eligible, dtype=bool)
    bits = np.asarray(predicted_bits, dtype=float)

    if mask.shape != (n,) or bits.shape != (n,):
        raise ValueError("Expected one value per vehicle")

    if not np.all(np.isfinite(bits)) or np.any(bits < 0):
        raise ValueError("Predicted bits must be finite and nonnegative")

    return mask, bits


def _top_k(mask, scores, k):
    ids = np.flatnonzero(mask).tolist()
    return sorted(ids, key=lambda i: (-scores[i], i))[:k]


class RoundRobin:
    def __init__(self, n, k=3):
        self.n, self.k = n, k
        self.cursor = 0

    def select(self, eligible, predicted_bits):
        mask, _ = _inputs(eligible, predicted_bits, self.n)
        selected = []

        for offset in range(self.n):
            i = (self.cursor + offset) % self.n

            if mask[i]:
                selected.append(i)

                if len(selected) == self.k:
                    break

        if selected:
            self.cursor = (selected[-1] + 1) % self.n

        return selected


class MaxGoodput:
    def __init__(self, n, k=3):
        self.n, self.k = n, k

    def select(self, eligible, predicted_bits):
        mask, bits = _inputs(eligible, predicted_bits, self.n)
        return _top_k(mask, bits, self.k)


class ProportionalFair:
    def __init__(self, n, k=3, alpha=0.05):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

        self.n, self.k = n, k
        self.alpha = alpha
        self.avg = np.ones(n, dtype=float)

    def select(self, eligible, predicted_bits):
        mask, bits = _inputs(eligible, predicted_bits, self.n)

        scores = bits / (self.avg + 1e-8)

        return _top_k(mask, scores, self.k)

    def update(self, delivered_bits):
        _, bits = _inputs(
            [True] * self.n, delivered_bits, self.n
        )

        self.avg = (
            (1 - self.alpha) * self.avg
            + self.alpha * bits
        )