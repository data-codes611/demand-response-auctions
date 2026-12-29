"""Nonnegative prices from an ordinary relaxation, evaluated again in integer arithmetic."""
from ortools.linear_solver import pywraplp


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def ceildiv(a, b):
    return -(-a // b)


class Prices:
    def __init__(self, g):
        self.g = g
        lp = self.lp = pywraplp.Solver.CreateSolver("GLOP")
        inf = lp.infinity()
        R = lp.NumVar(-inf, inf, "")
        lp.Minimize(R)
        self.cap = lp.Constraint(-inf, 0)
        self.rows = []
        for j, v in enumerate(g.right):
            row = lp.Constraint(-inf, v if j else v / 1e8)
            if 1 <= j <= g.firms:
                row.SetCoefficient(R, -1)
            self.rows.append(row)
        self.vars = []
        for menu in g.ordinary:
            group = lp.Constraint(1, 1)
            variables = []
            for a in menu:
                y = lp.NumVar(0, inf, "")
                group.SetCoefficient(y, 1)
                if a.splits:
                    self.cap.SetCoefficient(y, 1)
                for j, v in enumerate(a.use):
                    if v:
                        self.rows[j].SetCoefficient(y, v if j else v / 1e8)
                variables.append(y)
            self.vars.append(variables)

    def solve(self, k):
        self.cap.SetUb(k)
        assert self.lp.Solve() == pywraplp.Solver.OPTIMAL
        cost, *weights = [max(0, -row.dual_value()) for row in self.rows]
        price = (round(1e8 * cost),) + tuple(round(w * 10**16) for w in weights)
        assert sum(price[1 : 1 + self.g.firms]) > 0
        policy = [
            menu[max(range(len(y)), key=lambda j: y[j].solution_value())]
            for menu, y in zip(self.g.ordinary, self.vars)
        ]
        return Support(self.g, price), policy


class Support:
    def __init__(self, g, price):
        self.price = price
        self.weight = sum(price[1 : g.firms + 1])
        self.offset = dot(price, g.right)
        self.zero = []
        self.saving = []
        for menu in g.ordinary:
            pairs = [(a.splits, dot(price, a.use)) for a in menu]
            w = min(v for j, v in pairs if not j)
            self.zero.append(w)
            self.saving.append(w - min(v for j, v in pairs))
        self.prefix = [sum(self.zero) - self.offset]
        for v in sorted(self.saving, reverse=True):
            self.prefix.append(self.prefix[-1] - v)
        self.prefix += 2 * [self.prefix[-1]]

    def lower(self, k):
        return ceildiv(self.prefix[k], self.weight)

    def outside(self, c, r):
        # Undo cell c in a top-r list. If c was inside, the next saving enters.
        return (
            self.prefix[r]
            - self.zero[c]
            + max(0, self.saving[c] - self.prefix[r] + self.prefix[r + 1])
        )

    def allowance(self, c, r, m):
        return m * self.weight - self.outside(c, r)


def clipped(weights, c, k, m, edge):
    l = 0
    u = edge.length
    for s in weights:
        rhs = s.allowance(c, k - 2, m) - dot(s.price, edge.use)
        slope = dot(s.price, edge.step)
        if slope > 0:
            u = min(u, rhs // slope)
        elif slope < 0:
            l = max(l, ceildiv(-rhs, -slope))
        elif rhs < 0:
            return None
        if l > u:
            return None
    return l, u
