"""Fixed-offer procurement. A tick = 0.1 MW for 30 min. Supported by National Energy SO Open Data."""
import csv
import math
from collections import Counter, defaultdict

# https://www.neso.energy/data-portal/demand-flexibility
# https://www.neso.energy/data-portal/neso-open-licence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from ortools.graph.python import min_cost_flow
from ortools.sat.python import cp_model as cp

from models.paths import AUCTIONS as ROOT
from models.paths import DATA

MONEY = 20_000_000


def read(f):
    with Path(f).open(encoding="utf-8-sig") as h:
        yield from csv.DictReader(h)


def save(file, rows):
    with (ROOT / file).open("w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scale(s, v):
    a = Decimal(s) * v
    assert a == int(a) and a >= 0
    return int(a)


class Bid(NamedTuple):
    h: str
    i: str
    v: int
    p: int
    a: int
    line: int


class Event:
    def __init__(self, e, date, way, tag):
        self.e, self.date, self.way, self.tag = e, date, way, tag
        self.b = []

    def prepare(self):
        self.groups = defaultdict(list)
        self.local = defaultdict(Counter)
        self.base = Counter()
        for b in self.b:
            self.groups[b.h].append(b)
            self.local[b.h][b.i] += b.a
            self.base[b.i] += b.a
        self.d = {h: sum(c.values()) for h, c in self.local.items()}
        self.peak = {h: max(c.values()) for h, c in self.local.items()}
        self.mix = [h for h, B in self.groups.items() if 0 < self.d[h] < sum(b.v for b in B)]
        self.Q = sum(self.base.values())
        self.R = max(self.base.values())
        self.H = sum(b.p * b.a for b in self.b)
        self.hist = {b: b.a for b in self.b}
        self.info = dict(
            event=self.e,
            date=self.date,
            way=self.way,
            tag=self.tag,
            mixed=len(self.mix),
            ticks=self.Q,
            R_hist=self.R,
            raw_hist=self.H,
            dominant=max(self.base, key=self.base.get),
        )


def load(old=False):
    E = {}
    seen = set()
    for j, r in enumerate(read(DATA / ("archive.csv" if old else "offers.csv")), 2):
        if r["Service Requirement Type"] != "Live":
            continue
        dt = datetime.strptime(r["Delivery Date"], "%d/%m/%Y").date().isoformat()
        e = dt if old else r["Event ID"]
        h = r["From" if old else "From_UTC"]
        v = scale(r["DFS Volume MW" if old else "DFS Procured MW"], 10)
        p = scale(r["Utilisation Price GBP per MWh"], 10**6)
        assert v > 0 and r["Status"] in ("Accepted", "Rejected")
        if old and tuple(r.values()) in seen:
            continue
        seen.add(tuple(r.values()))
        if e not in E:
            E[e] = Event(e, dt, r.get("Event Type", "Archive"), r.get("Event Tag", "Day"))
        assert E[e].date == dt
        E[e].b.append(
            Bid(h, r["Registered DFS Participant"], v, p, v if r["Status"] == "Accepted" else 0, j)
        )
    for x in E.values():
        x.prepare()
    if not old:
        assert len(E) == 227 and sum(len(x.mix) for x in E.values()) == 543
    return {e: x for e, x in E.items() if x.Q > 0}


def need(B, D, C):
    bit = 1
    base = 0
    gains = []
    offers = defaultdict(list)
    for b in B:
        offers[b.i].append(b.v)
    for V in offers.values():
        a = 1
        for v in V:
            a |= a << v
        a &= (1 << (C + 1)) - 1
        u = a.bit_length() - 1
        base += u
        gains.append(min(C, sum(V)) - u)
        if not (bit >> D) & 1:
            bits = 0
            while a:
                z = a & -a
                bits |= bit << (z.bit_length() - 1)
                a -= z
            bit = bits & ((1 << (D + 1)) - 1)
    if base >= D:
        return 0 if (bit >> D) & 1 else 1
    for k, g in enumerate(sorted(gains, reverse=True), 1):
        base += g
        if base >= D:
            return k
    return None


class Problem:
    def __init__(self, x):
        self.x = x
        self.c = {}
        self.needs = {}
        for h in x.mix:
            C = x.peak[h]
            k = need(x.groups[h], x.d[h], C)
            if k is not None:
                self.c[h] = C
                self.needs[h] = k
        self.B = [b for b in x.b if b.h in self.c]
        self.fixed = Counter()
        self.fixed_cost = 0
        for b in x.b:
            if b.h not in self.c:
                self.fixed[b.i] += b.a
                self.fixed_cost += b.a * b.p
        self.U = sum(x.d[h] for h in self.c)
        self.S = defaultdict(list)
        for b in self.B:
            self.S[b.h, b.i].append(b)
        self.firms = sorted(x.base)
        nodes = [*self.c, *self.S, *self.firms, None]
        self.id = {a: j for j, a in enumerate(nodes)}
        assert len(nodes) == len(self.id)

    def flow(self, M):
        if max(self.fixed.values(), default=0) > M:
            return None
        g = min_cost_flow.SimpleMinCostFlow()
        for h in self.c:
            g.set_node_supply(self.id[h], self.x.d[h])
        g.set_node_supply(self.id[None], -self.U)
        for h, i in self.S:
            g.add_arc_with_capacity_and_unit_cost(self.id[h], self.id[h, i], self.c[h], 0)
        for i in self.firms:
            g.add_arc_with_capacity_and_unit_cost(self.id[i], self.id[None], M - self.fixed[i], 0)
        arcs = {
            b: g.add_arc_with_capacity_and_unit_cost(self.id[b.h, b.i], self.id[b.i], b.v, b.p)
            for b in self.B
        }
        status = g.solve()
        if status == g.INFEASIBLE:
            return None
        assert status == g.OPTIMAL, status
        return self.metrics({b: g.flow(j) for b, j in arcs.items()}, M)

    def frontier(self, budget=None):
        lo = max(max(self.fixed.values(), default=0), math.ceil(self.x.Q / len(self.firms))) - 1
        hi = self.x.Q if budget is None else self.x.R
        while hi > lo + 1:
            m = (hi + lo) // 2
            sol = self.flow(m)
            if sol and (budget is None or sol["raw"] <= budget):
                hi = m
            else:
                lo = m
        sol = self.flow(hi)
        assert sol and sol["R"] == hi and (budget is None or sol["raw"] <= budget)
        return sol

    def metrics(self, alloc, M=None):
        A = {b: alloc[b] if b.h in self.c else b.a for b in self.x.b}
        totals = Counter()
        local = defaultdict(Counter)
        partial = Counter()
        cost = 0
        for b, q in A.items():
            assert 0 <= q <= b.v and int(q) == q
            if 0 < q < b.v:
                partial[b.h] += 1
            totals[b.i] += q
            local[b.h][b.i] += q
            cost += q * b.p
        for h, q in local.items():
            assert sum(q.values()) == self.x.d[h]
            assert max(q.values()) <= self.c.get(h, self.x.peak[h])
        R = max(totals.values())
        assert M is None or R <= M
        return dict(
            R=R, k=sum(partial.values()), max_k=max(partial.values(), default=0), raw=cost, alloc=A
        )

    def solve(self, *, budget, lb, policy="flex", blocked=None, limit=6, fee=0, only=None):
        # Integer raw cost, one thread. Never treat a primal incumbent as a proof.
        x = self.x
        m = cp.CpModel()
        qs = {}
        z = {}
        group = defaultdict(list)
        for b in self.B:
            v = min(b.v, self.c[b.h])
            part = b.v > 1 and b.i != blocked and (only is None or b.i == only)
            if part:
                q = m.new_int_var(0, v, "")
                f = m.new_bool_var("")
                a = m.new_bool_var("")
                z[b] = a
                m.add(f + a <= 1)
                m.add(q >= b.v * f + a)
                m.add(q <= b.v * f + (b.v - 1) * a)
            else:
                q = m.new_bool_var("") * b.v
            qs[b] = q
            group[b.i].append(q)
        for (h, i), B in self.S.items():
            m.add(sum(qs[b] for b in B) <= self.c[h])
            m.add(sum(z[b] for b in B if b in z) <= 1)
        for h in self.c:
            B = x.groups[h]
            m.add(sum(qs[b] for b in B) == x.d[h])
            kk = sum(z[b] for b in B if b in z)
            m.add(kk >= self.needs[h])
            if policy == "slot":
                m.add(kk <= 1)
        R = m.new_int_var(lb, x.Q, "R")
        for i in self.firms:
            m.add(sum(group[i]) + self.fixed[i] <= R)
        K = sum(z.values())
        # Subtract one common price per half-hour before optimizing.
        ref = {h: min(b.p for b in x.groups[h]) for h in self.c}
        offset = self.fixed_cost + sum(x.d[h] * p for h, p in ref.items())
        g = math.gcd(*[b.p - ref[b.h] for b in self.B], fee) or 1
        cost = sum(q * ((b.p - ref[b.h]) // g) for b, q in qs.items()) + K * (fee // g)
        m.add(cost <= (budget - offset) // g)
        m.minimize(R)
        s = cp.CpSolver()
        s.parameters.num_search_workers = 1
        s.parameters.max_time_in_seconds = limit
        status = s.solve(m)
        if status in (cp.UNKNOWN, cp.FEASIBLE):
            print("retry", x.e, policy, s.status_name(status), s.best_objective_bound, flush=True)
            s.parameters.max_time_in_seconds = max(120, limit)
            status = s.solve(m)
            if status in (cp.UNKNOWN, cp.FEASIBLE):
                raise RuntimeError(s.response_stats())
        if status != cp.OPTIMAL:
            raise RuntimeError(s.response_stats())
        sol = self.metrics({b: s.value(a) for b, a in qs.items()})
        assert sol["k"] == s.value(K) and sol["R"] <= s.value(R)
        assert sol["raw"] + fee * sol["k"] == offset + g * s.value(cost) <= budget
        return dict(status=s.status_name(status), **sol)
