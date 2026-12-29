"""Exact exposure curves with zero, one specified, or one freely placed exception."""
from models.auction.model import cp
from models.interval.geometry import Geometry
from models.interval.support import Prices, clipped, dot


def integer(g, k, lo, hi, prices, edges=None, targets=None):
    if lo > hi:
        return None
    m = cp.CpModel()
    R = m.new_int_var(lo, hi, "")
    special = []
    total = []
    choices = []
    demand = [[] for _ in g.right]
    for c, menu in enumerate(g.ordinary):
        candidates = []
        for a in menu:
            r = k - a.splits - int(edges is not None)
            if r < 0 or any(dot(s.price, a.use) > s.allowance(c, r, hi) for s in prices):
                continue
            candidates.append((a, 0, 0))
        if edges:
            candidates += edges.get(c, [])
        if not candidates:
            return None
        decisions = []
        for a, l, u in candidates:
            flag = m.new_bool_var("") if len(candidates) > 1 else 1
            t = flag * l
            if u > l:
                t = m.new_int_var(0, u, "")
                m.add(t <= u * flag)
                if l:
                    m.add(t >= l * flag)
            if a.splits == 2:
                special.append(flag)
                if targets[c] < hi:
                    if isinstance(flag, int):
                        m.add(R <= targets[c])
                    else:
                        m.add(R <= targets[c]).only_enforce_if(flag)
            if a.splits:
                total.append(a.splits * flag)
            for j, v in enumerate(a.use):
                if v:
                    demand[j].append(v * flag)
                if a.step[j]:
                    demand[j].append(a.step[j] * t)
            decisions.append((flag, t, a))
        if len(decisions) > 1:
            m.add_exactly_one([b for b, _, _ in decisions])
        choices.append(decisions)
    if edges is not None:
        m.add(sum(special) == 1)
    m.add(sum(total) <= k)
    for j, v in enumerate(g.right):
        m.add(sum(demand[j]) <= v + (R if 1 <= j <= g.firms else 0))
    m.minimize(R)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_presolve_iterations = 1
    solver.parameters.linearization_level = 2
    status = solver.solve(m)
    if status == cp.INFEASIBLE:
        return None
    assert status == cp.OPTIMAL, solver.status_name(status)
    plan = {}
    waiver = None
    for c, decisions in enumerate(choices):
        t, a = next((t, a) for b, t, a in decisions if solver.value(b))
        plan[g.cells[c]] = a.at(solver.value(t))
        if a.splits == 2:
            waiver = c
    return solver.value(R), plan, waiver


def evaluate(g, policy, k):
    cover = [sum(xs) for xs in zip(*(a.use for a in policy))]
    upper = max([g.lb] + [cover[i] - g.right[i] for i in range(1, g.firms + 1)])
    if sum(a.splits for a in policy) <= k and all(
        v <= cap for v, cap in zip(cover, g.limits(upper))
    ):
        return upper, {c: a.quantities for c, a in zip(g.cells, policy)}, None


def ordinary(g, pricer, profile=False):
    book = g.book
    best = (book.x.R, {c: tuple(b.a for b in group) for c, group in book.groups.items()}, None)
    paths = []
    weights = []
    floor = g.lb
    for k in [book.size, *range(book.size)]:
        dual, policy = pricer.solve(k)
        lo = max(floor, dual.lower(k))
        candidate = evaluate(g, policy, k)
        before = best
        if candidate and candidate[0] < best[0]:
            best = candidate
        assert lo <= best[0]
        if lo < best[0]:
            g.stats["ordinary_ip"] += 1
            if profile:
                from models.interval.labels import frontier

                try:
                    choice = frontier(g, k, lo, best[0] - 1, [dual]).get(None)
                except OverflowError:
                    g.stats["fallback"] += 1
                    choice = integer(g, k, lo, best[0] - 1, [dual])
            else:
                choice = integer(g, k, lo, best[0] - 1, [dual])
            if choice:
                best = choice
        else:
            g.stats["rounded"] += 1
        if k == book.size:
            saturation = best
            limit = dual
            floor = best[0]
            best = before
            continue
        paths.append(best)
        weights.append(dual)
        if best[0] == floor:
            paths.extend([best] * (book.end - k))
            break
    if len(paths) == book.size:
        paths.extend([saturation] * 2)
    return paths, weights + [limit] * (book.end + 1 - len(weights))


def exception(g, S, duals, screen, profile=False):
    n = g.book.size
    possible = [i for i in range(n) if g.edges[i]]
    local = [None] * n
    end = g.book.end
    minimum = [g.lb] * n
    terminal = {}
    for k in [end, *range(2, end)]:
        path = S[k]
        if path[0] == g.lb:
            continue
        bound = path[0] - 1
        weights = duals[k - 1 : k + 1]
        floor = max(g.lb, max(p.lower(k - 1) for p in weights))
        g.stats["eligible"] += n
        g.stats["potential"] += len(possible)
        targets = {}
        candidates = {}
        for c in possible:
            if c in terminal and terminal[c][0] <= k:
                local[c] = terminal[c][1]
            target = min(bound, local[c][0] - 1) if local[c] else bound
            if target < minimum[c]:
                continue
            g.stats["live"] += 1
            g.stats["plain"] += int(max(p.lower(k) for p in weights) <= target)
            if screen and target < floor:
                continue
            g.stats["lag"] += 1
            choices = []
            for a in g.edges[c]:
                interval = clipped(weights, c, k, target, a) if screen else (0, a.length)
                if interval is not None:
                    choices.append((a, *interval))
                    g.stats["short_edges"] += 1
                    g.stats["short_ticks"] += interval[1] - interval[0] + 1
            if choices:
                candidates[c] = choices
                targets[c] = target
        g.stats["survived"] += len(candidates)
        batch = candidates and profile
        if batch:
            from models.interval.labels import frontier

            try:
                pool = frontier(g, k, floor, max(targets.values()), weights, candidates, targets)
                g.stats["exception_ip"] += 1
            except OverflowError:
                g.stats["fallback"] += 1
                batch = False
        while candidates:
            if batch:
                ans = pool.popitem()[1] if pool else None
            else:
                g.stats["exception_ip"] += 1
                ans = integer(
                    g,
                    k,
                    floor if screen else g.lb,
                    max(targets.values()),
                    weights if screen else [],
                    candidates,
                    targets,
                )
            if not ans:
                break
            value, plan, c = ans
            assert c in candidates and value <= targets[c]
            del candidates[c], targets[c]
            g.stats["records"] += 1
            if k == end:
                actual = g.book.verify(plan, k, value, g.cells[c])[1]
                terminal[c] = actual, ans
                yield actual, ans
            else:
                local[c] = ans
                yield k, ans
        if k == end:
            minimum = [terminal[c][1][0] if c in terminal else path[0] for c in range(n)]


def solve(book, zone, screen=True, profile=False):
    g = Geometry(book, zone)
    stats = g.stats
    stats.update(active=g.firms, peaks=len(g.axes) - g.firms, cells=book.size, lower=g.lb)
    if book.x.R == g.lb:
        path = (book.x.R, {c: tuple(b.a for b in group) for c, group in book.groups.items()}, None)
        return [path] * (book.end + 1), [], stats
    assert g.firms
    S, weights = ordinary(g, Prices(g), profile)
    steps = sorted(exception(g, S, weights, screen, profile), key=lambda t: (t[0], t[1][2]))
    return S, steps, stats
