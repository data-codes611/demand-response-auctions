"""One symbolic interval per prefix. Use the compiled interval sweep."""
import ctypes as C
import os
from array import array

from models.interval.support import dot
from models.paths import NATIVE as folder

extension = ".dll" if os.name == "nt" else ".so"


def library(name):
    lib = C.CDLL(str(folder / (name + extension)))
    lib.sweep.argtypes = [C.POINTER(word), C.POINTER(word)]
    lib.sweep.restype = C.c_int
    return lib


word = C.c_int64
dll = library("sweep")


def frontier(g, k, lo, hi, prices, edges=None, targets=None):
    if edges is not None:
        return sweep(g, k, lo, hi, prices, edges, targets)
    # Start at the certified lower bound. Widen only if necessary.
    step = 1
    while True:
        cap = min(hi, lo + step - 1)
        answers = sweep(g, k, lo, cap, prices, None, None)
        if answers or cap == hi:
            return answers
        step *= 2


def sweep(g, k, lo, hi, prices, edges, targets):
    need = edges is not None
    menus = []
    for c, opts in enumerate(g.ordinary):
        menu = []
        for a in opts:
            r = k - a.splits - need
            if r >= 0 and all(dot(s.price, a.use) <= s.allowance(c, r, hi) for s in prices):
                menu.append((a, 0, 0))
        if need:
            menu.extend(edges.get(c, []))
        if not menu:
            return {}
        menus.append((c, menu))

    # Keep cells contributing to the same local peak together, in decreasing potential use.
    def order(item):
        i, menu = item
        load = max(
            (
                max(a.use[j] + a.step[j] * l, a.use[j] + a.step[j] * u)
                for a, l, u in menu
                for j in range(g.firms + 1, len(g.right))
            ),
            default=0,
        )
        return (not load, g.cells[i][0] if load else "", -load, need and i in edges, len(menu))

    menus.sort(key=order)
    weights = list(dict.fromkeys(s.price for s in prices))
    n = len(menus)
    # Bounds on every cumulative entry and scalar product in the native pass.
    data = [n, len(g.right), g.firms, k, int(need), len(weights), lo, hi, *g.right]
    for p in weights:
        data.extend(p)
    bound = sum(abs(v) for v in g.right) + hi * g.firms
    for c, menu in menus:
        data.extend([c, len(menu), targets.get(c, hi) if need else hi])
        extent = 0
        for a, l, u in menu:
            data.extend([a.splits, *a.use])
            if a.splits == 2:
                data.extend([l, u, *a.step])
            extent = max(extent, sum(abs(v) + u * abs(t) for v, t in zip(a.use, a.step)))
        bound += extent
    if bound >= 2**60 or max(map(abs, data)) >= 2**61:
        raise OverflowError("native input range")
    data = array("q", data)
    out = (word * (2 + (n + 1) * (n + 2)))()
    status = dll.sweep((word * len(data)).from_buffer(data), out)
    if status in [-1, -2]:
        raise OverflowError("native label capacity")
    assert status == 0, status
    g.stats["passes"] += 1
    g.stats["labels"] += out[0]
    g.stats["width"] = max(g.stats["width"], out[1])
    answers = {}
    for c in targets if need else [None]:
        j = 2 + (0 if c is None else c + 1) * (n + 2)
        if not out[j]:
            continue
        t = out[j + 1]
        plan = {}
        for i, (idx, menu) in enumerate(menus):
            a, l, u = menu[out[j + 2 + i]]
            if a.splits == 2:
                assert idx == c and l <= t <= u
            plan[g.cells[idx]] = a.at(t if a.splits == 2 else 0)
        answers[c] = (out[j] - 1, plan, c)
    return answers
