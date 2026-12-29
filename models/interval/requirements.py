"""Compile the worst loss over all cost steps into indispensable approval requirements."""
from collections import Counter
from itertools import combinations_with_replacement


def compress(requests):
    # Each vector gives the losses without approval and then with each individual zone.
    top = {}
    raw = 0
    for e, c, v in requests:
        assert min(v) == 0 and max(v) == v[0]
        for d in set(v) - {0}:
            m = sum(1 << j for j, x in enumerate(v[1:]) if x < d)
            assert m
            if m not in top or d > top[m][0]:
                top[m] = (d, e, c)
            raw += 1
    kept = {}
    for m in sorted(top, key=lambda s: (s.bit_count(), s)):
        if not any(t & m == t and val[0] >= top[m][0] for t, val in kept.items()):
            kept[m] = top[m]
    return raw, len(top), kept


def minimum(weights, loss):
    forced = sum(m for m, w in weights.items() if w > loss and m.bit_count() == 1)
    residual = [m for m, w in weights.items() if w > loss and not m & forced]
    if not residual:
        return forced
    # dp[state] stores a smallest list hitting the indicated residual requirements.
    used = 0
    for s in residual:
        used |= s
    dp = {0: forced}
    while used:
        bit = used & -used
        used -= bit
        hits = sum(1 << i for i, m in enumerate(residual) if m & bit)
        for j, p in list(dp.items()):
            q = j | hits
            if q not in dp or dp[q].bit_count() > p.bit_count() + 1:
                dp[q] = p | bit
    return dp[(1 << len(residual)) - 1]


def selfcheck():
    import random

    rng = random.Random(13638)
    n = 0
    for a in combinations_with_replacement(range(1, 16), 3):
        weights = {x: 1 for x in a}
        assert minimum(weights, 0).bit_count() == min(
            v.bit_count() for v in range(16) if all(v & m for m in a)
        )
        n += 1
    print("minimum covers matched:", n)
    mixed = Counter()
    for _ in range(200):
        z = rng.randint(2, 8)
        queries = []
        for i in range(rng.randint(1, 18)):
            v = [rng.randint(0, 12) for j in range(z)]
            v[rng.randrange(z)] = 0
            queries.append((i, 0, [max(v)] + v))
        _, _, marks = compress(queries)
        w = {m: v[0] for m, v in marks.items()}
        brute = {}
        for x in range(1 << z):
            brute[x] = max(
                min([v[0]] + [v[i + 1] for i in range(z) if x >> i & 1]) for _, _, v in queries
            )
            assert brute[x] == max((d for m, d in w.items() if not x & m), default=0)
        for d in range(13):
            p = minimum(w, d)
            assert brute[p] <= d and p.bit_count() == min(
                x.bit_count() for x, l in brute.items() if l <= d
            )
            mixed["thresholds"] += 1
        mixed["lists"] += len(brute)
    print("200 regret tables matched:", dict(mixed))


if __name__ == "__main__":
    selfcheck()
