import numpy as np

INF = 2**60
ZERO = np.array([[0]], dtype="int64")


def prune(A):
    # A[k,x] need only retain costs strictly better than every smaller k at the same x.
    if len(A) > 1:
        A[1:][A[1:] >= np.minimum.accumulate(A[:-1], axis=0)] = INF
    r = np.flatnonzero(np.min(A, axis=1) < INF)
    return A[: r[-1] + 1] if len(r) else A[:1]


def cell(bids, C):
    """Whole-bid knapsack or greedy linear filling solves the complete cell frontier."""
    C = min(C, sum(v for v, c in bids))
    A = np.full((2, C + 1), INF, dtype="int64")
    A[:, 0] = 0
    at = 0
    for v, c in sorted(bids, key=lambda b: b[1]):
        if v <= C:
            A[0, v:] = np.minimum(A[0, v:], A[0, :-v] + v * c)
        n = min(v, C - at)
        if n:
            A[1, at + 1 : at + n + 1] = A[1, at] + np.arange(1, n + 1, dtype="int64") * c
            at += n
    return prune(A)


def merge(A, B, limit):
    """Min-plus convolution over split count and quantity, truncated at limit."""
    size = min(limit + 1, A.shape[1] + B.shape[1] - 1)
    F = np.full((len(A) + len(B) - 1, size), INF, dtype="int64")
    if np.count_nonzero(A < INF) > np.count_nonzero(B < INF):
        A, B = B, A
    for k, x in zip(*np.nonzero(A[:, :size] < INF)):
        n = min(size - x, B.shape[1])
        out = F[k : k + len(B), x : x + n]
        np.minimum(out, A[k, x] + B[:, :n], out=out)
    return prune(F)
