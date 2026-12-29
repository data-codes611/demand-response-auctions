"""Bid-level comparison. Reuse flow, group bounds, quota monotonicity and a shared exception search."""
from collections import defaultdict

from models.auction.model import Problem, cp
from models.interval.geometry import Geometry
from models.market.frontier import bounds


class BidModel:
    def __init__(self, g, z):
        self.g = g
        b = g.book
        x = b.x
        self.m = m = cp.CpModel()
        self.R = R = m.new_int_var(g.lb, x.R, "")
        self.q = {}
        flags = []
        self.special = {}
        p = Problem(x)
        cuts = defaultdict(list)
        firms = [i for i, _ in x.base.most_common()]
        owners = [firms[:1]]
        if b.size > 12:
            owners.extend([firms[0], i] for i in firms[1:])
        self.lb = list(map(max, zip(*(bounds(p, z, b.roster, b.end, S, cuts) for S in owners))))
        for c, (key, group) in enumerate(b.groups.items()):
            split = []
            for bid in group:
                v = bid.v
                full = m.new_bool_var("")
                if v == 1 or bid.i not in b.roster:
                    q = v * full
                else:
                    q = m.new_int_var(0, v, "")
                    a = m.new_bool_var("")
                    m.add(q >= v * full + a)
                    m.add(q <= v * full + (v - 1) * a)
                    split.append(a)
                self.q[bid] = q
            m.add(sum(self.q[j] for j in group) == sum(j.a for j in group))
            if len(split) > 1:
                flag = self.special[c] = m.new_bool_var("")
                m.add(sum(split) <= 1 + flag)
                m.add(sum(split) >= 2 * flag)
            else:
                flag = 0
            for subset, a, d, f in cuts[key]:
                m.add(sum(self.q[j] for j in subset) >= a0(a, d, f, sum(split), flag))
            flags.extend(split)
        self.K = sum(flags)
        for (t, i), group in p.S.items():
            m.add(sum(self.q.get(j, j.a) for j in group) <= x.peak[t])
        for i in x.base:
            m.add(b.locked[i] + sum(q for j, q in self.q.items() if j.i == i) <= R)
        m.add(sum(j.p * q for j, q in self.q.items()) + b.locked_cost <= b.budget)
        m.minimize(R)

    def optimize(self, k, lower, upper, targets=None):
        m = self.m.clone()
        m.add(self.R >= lower)
        m.add(self.R <= upper)
        m.add(self.K <= k)
        m.add(sum(self.special.values()) == int(targets is not None))
        if targets is not None:
            for c, flag in self.special.items():
                if c not in targets:
                    m.add(flag == 0)
                else:
                    m.add(self.R <= targets[c]).only_enforce_if(flag)
        solver = cp.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_presolve_iterations = 1
        solver.parameters.linearization_level = 2
        status = solver.solve(m)
        if status == cp.INFEASIBLE:
            return None
        assert status == cp.OPTIMAL, solver.status_name(status)
        plan = {
            cell: tuple(solver.value(self.q[j]) for j in group)
            for cell, group in self.g.book.groups.items()
        }
        w = next((c for c, v in self.special.items() if solver.value(v)), None)
        return solver.value(self.R), plan, w


def a0(whole, one, two, count, second):
    return whole - (whole - one) * count + (whole - 2 * one + two) * second


def solve(book, z):
    g = Geometry(book, z, False)
    stats = g.stats
    best = (book.x.R, {c: tuple(b.a for b in group) for c, group in book.groups.items()}, None)
    if best[0] == g.lb:
        return [best] * (book.end + 1), [], stats
    oracle = BidModel(g, z)

    def ordinary(k, low, prev):
        low = max(g.lb, low, oracle.lb[k])
        assert low <= prev[0]
        if low == prev[0]:
            return prev
        stats["ordinary_ip"] += 1
        choice = oracle.optimize(k, low, prev[0] - 1)
        return choice or prev

    last = ordinary(book.size, g.lb, best)
    S = []
    for k in range(book.size):
        best = ordinary(k, last[0], best)
        S.append(best)
    S.extend([last] * 2)
    steps = []
    minimum = [g.lb] * book.size
    incumbent = [book.x.R] * book.size
    terminal = {}
    for k in [book.end, *range(2, book.end)]:
        if S[k][0] == g.lb:
            continue
        floor = max(g.lb, oracle.lb[k])
        targets = {}
        for c in oracle.special:
            if c in terminal and terminal[c][0] <= k:
                incumbent[c] = terminal[c][1]
            v = min(incumbent[c], S[k][0]) - 1
            if v >= max(floor, minimum[c]):
                targets[c] = v
        while targets:
            stats["exception_ip"] += 1
            ans = oracle.optimize(k, floor, max(targets.values()), targets)
            if not ans:
                break
            value, plan, c = ans
            assert c in targets and value <= targets[c]
            del targets[c]
            if k == book.end:
                count = book.verify(plan, k, value, g.cells[c])[1]
                terminal[c] = count, value
                steps.append((count, ans))
            else:
                incumbent[c] = value
                steps.append((k, ans))
        if k == book.end:
            minimum = [terminal[c][1] if c in terminal else S[k][0] for c in range(book.size)]
    return S, sorted(steps, key=lambda t: (t[0], t[1][2])), stats
