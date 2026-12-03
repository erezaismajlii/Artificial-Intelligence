#!/usr/bin/env python3
"""Metaheuristics for torso decompositions (AI 2026/27, Detyra 2, task 4).

All methods search over permutations p of the vertices and minimise
A(p) = W_0 + ... + W_{n-1}, where W_t = max(d_t, ..., d_{n-1}) is the width of
the torso for threshold t (d_i = outdegree of the i-th vertex of p in the
filled graph).  Equivalently they maximise the hypervolume 501 n - A(p) of
the n points of p.  If the whole permutation is wider than 500 (infeasible:
scored with width 501), the search cost is 501 n + (n - k), k = position of
the first vertex with outdegree > 500, so that the search can still move
towards feasible permutations.  Every permutation that is accepted is offered
to an Archive, which keeps the Pareto front over all t (see torso.py).

Evaluation.  A move replaces the segment p[s..e] by a permutation of the same
vertices (shift = remove a vertex and insert it elsewhere, swap, ...).  The
prefix before s is unchanged, and after position e the same set of vertices
has been eliminated, so the remaining graph is the same as before (the torso
of a set does not depend on the elimination order): the outdegrees after e
are unchanged.  Evaluator therefore
  * restarts the elimination game from a stored snapshot shortly before s and
    eliminates only the new segment;
  * computes the suffix maxima inside the segment with a monotonic stack and
    corrects the suffix maxima before s with "previous greater element" jumps;
  * abandons a candidate as soon as a lower bound reaches the limit.
"""

import math
import random
import time

import torso as T
from torso import popcount, bits

INF = T.INFINITE
COUNTER = [0]       # candidate evaluations in this process (incremental + full)
CHECKPOINT = [None]  # optional callable(run): called at most every CHECKPOINT_EVERY s (long_runs.py)
CHECKPOINT_EVERY = 300.0
LOG = [None]        # optional callable(text): step log of every new best (run_easy.py --verbose)


# ----------------------------------------------------------------- evaluator

class Evaluator(object):
    """Current permutation with incremental evaluation of segment moves."""

    def __init__(self, graph, order, interval=None):
        self.graph = graph
        self.n = graph.n
        self.K = interval or max(4, int(round(math.sqrt(graph.n))))
        self.penalty = graph.n * T.PENALTY_WIDTH
        self.set_order(order)

    # -------------------------------------------------------------- state

    def set_order(self, order):
        g, n, K = self.graph, self.n, self.K
        COUNTER[0] += 1
        self.order = list(order)
        adj = list(g.adj)
        alive = g.full
        snaps = []
        deg = [0] * n
        self.feasible = True
        for k in range(n):
            if k % K == 0:
                snaps.append((list(adj), alive))
            v = self.order[k]
            alive ^= 1 << v
            nb = adj[v] & alive
            d = popcount(nb)
            if d > T.MAX_WIDTH:                 # infeasible: stop, graded penalty
                self.feasible = False
                self.area = self.penalty + (n - k)
                self.snaps, self.deg = snaps, deg
                return
            deg[k] = d
            if d > 1:
                rest = nb
                while rest:
                    low = rest & -rest
                    adj[low.bit_length() - 1] |= nb
                    rest ^= low
        self.snaps = snaps
        self.deg = deg
        self._tables()

    def _tables(self):
        """SM[k] = max(deg[k..n-1]) (torso widths), SS[k] = SM[k] + ... + SM[n-1],
        prv[k] = last j < k with deg[j] > deg[k], LS[s] = sum_{t<s} max(deg[t..s-1])."""
        n, deg = self.n, self.deg
        SM = [0] * (n + 1)
        SS = [0] * (n + 1)
        w = total = 0
        for k in range(n - 1, -1, -1):
            d = deg[k]
            if d > w:
                w = d
            SM[k] = w
            total += w
            SS[k] = total
        prv = [-1] * n
        LS = [0] * (n + 1)
        stack, values, counts = [], [], []
        current = 0
        for k in range(n):
            d = deg[k]
            while stack and deg[stack[-1]] <= d:
                stack.pop()
            prv[k] = stack[-1] if stack else -1
            stack.append(k)
            c = 1
            while values and values[-1] <= d:
                current -= values.pop() * counts[-1]
                c += counts.pop()
            values.append(d)
            counts.append(c)
            current += d * c
            LS[k + 1] = current
        self.SM, self.SS, self.prv, self.LS = SM, SS, prv, LS
        self.area = total

    def widths(self):
        """Torso widths W_0..W_{n-1} of the current permutation."""
        if not self.feasible:
            return [T.PENALTY_WIDTH] * self.n
        return self.SM[:self.n]

    # ------------------------------------------------------------ evaluation

    def evaluate(self, s, e, segment, limit=INF):
        """Cost of the permutation with order[s..e] replaced by `segment` (same
        vertices), or None if it is >= limit."""
        COUNTER[0] += 1
        if not self.feasible:
            candidate = self.order[:s] + segment + self.order[e + 1:]
            return T.area(self.graph, candidate, limit)
        n, K, deg = self.n, self.K, self.deg
        SM, SS, LS = self.SM, self.SS, self.LS
        order = self.order
        b = s - s % K
        snap_adj, alive = self.snaps[b // K]
        adj = list(snap_adj)
        for k in range(b, s):                      # unchanged part before s
            v = order[k]
            alive ^= 1 << v
            if deg[k] > 1:
                nb = adj[v] & alive
                rest = nb
                while rest:
                    low = rest & -rest
                    adj[low.bit_length() - 1] |= nb
                    rest ^= low
        c = SM[e + 1]                              # torso width right of the segment
        right = SS[e + 1]
        left_bound = LS[s]
        values, counts = [], []
        seg = 0                                    # sum_{t=s}^{k} max(c, d_t..d_k)
        cur = c                                    # max(c, d_s..d_k)
        k = s
        for v in segment:
            alive ^= 1 << v
            nb = adj[v] & alive
            d = popcount(nb)
            if d > T.MAX_WIDTH:
                value = self.penalty + (n - k)
                return value if value < limit else None
            dd = d if d > c else c
            cc = 1
            while values and values[-1] <= dd:
                seg -= values.pop() * counts[-1]
                cc += counts.pop()
            values.append(dd)
            counts.append(cc)
            seg += dd * cc
            if dd > cur:
                cur = dd
            bound = right + seg + (e - k) * c + (left_bound if left_bound > s * cur else s * cur)
            if bound >= limit:
                return None
            if d > 1:
                rest = nb
                while rest:
                    low = rest & -rest
                    adj[low.bit_length() - 1] |= nb
                    rest ^= low
            k += 1
        new_m, old_m = cur, SM[s]                  # torso width from s on, new / old
        total = right + seg + SS[0] - SS[s]
        if new_m != old_m:                         # correct the suffix maxima before s
            high = new_m if new_m > old_m else old_m
            prv = self.prv
            r = s - 1
            while r >= 0:
                value = deg[r]
                if value >= high:
                    break
                j = prv[r]
                total += (r - j) * ((value if value > new_m else new_m) -
                                    (value if value > old_m else old_m))
                r = j
        return total if total < limit else None

    def apply(self, s, e, segment):
        """Make the move permanent (snapshots between s and e, tables)."""
        if not self.feasible:
            self.set_order(self.order[:s] + segment + self.order[e + 1:])
            return
        n, K = self.n, self.K
        order = self.order
        order[s:e + 1] = segment
        b = s - s % K
        snap_adj, alive = self.snaps[b // K]
        adj = list(snap_adj)
        deg = self.deg
        for k in range(b, e + 1):
            if k % K == 0 and k > s:
                self.snaps[k // K] = (list(adj), alive)
            v = order[k]
            alive ^= 1 << v
            nb = adj[v] & alive
            d = popcount(nb)
            if d > T.MAX_WIDTH:                    # should not happen for accepted moves
                self.set_order(order)
                return
            deg[k] = d
            if d > 1:
                rest = nb
                while rest:
                    low = rest & -rest
                    adj[low.bit_length() - 1] |= nb
                    rest ^= low
        self._tables()


# --------------------------------------------------------------------- moves

def shift_move(order, i, j):
    """Move the vertex at position i to position j: (s, e, new segment).
    Note: a shift by one position is the same as a swap of neighbours."""
    if i < j:
        return i, j, order[i + 1:j + 1] + [order[i]]
    return j, i, [order[i]] + order[j:i]


def swap_move(order, i, j):
    if i > j:
        i, j = j, i
    if j == i + 1:
        return i, j, [order[j], order[i]]
    return i, j, [order[j]] + order[i + 1:j] + [order[i]]


def shift_moved(order, i, j):
    """Vertices that change their relative order with others: the shifted one
    (plus its neighbour for a distance of one, which is a swap)."""
    return (order[i], order[j]) if abs(i - j) == 1 else (order[i],)


def random_distance(rng, n, local=False):
    """Log-uniform distance 1..n-1 (small moves are frequent, long ones possible)."""
    top = min(n - 1, 8) if local else n - 1
    return max(1, int(math.exp(rng.random() * math.log(top + 1))))


def _positions(rng, n, local):
    while True:
        i = rng.randrange(n)
        dist = random_distance(rng, n, local)
        j = i + dist if rng.random() < 0.5 else i - dist
        if 0 <= j < n:
            return i, j


def random_shift(rng, ev, local=False, with_moved=False):
    i, j = _positions(rng, ev.n, local)
    move = shift_move(ev.order, i, j)
    return move + (shift_moved(ev.order, i, j),) if with_moved else move


def random_swap(rng, ev, local=False, with_moved=False):
    i, j = _positions(rng, ev.n, local)
    move = swap_move(ev.order, i, j)
    return move + ((ev.order[i], ev.order[j]),) if with_moved else move


def random_move(rng, ev, swap_rate=0.2, with_moved=False):
    """Default neighbourhood: random shift (80%) or random swap (20%)."""
    if rng.random() < swap_rate:
        return random_swap(rng, ev, with_moved=with_moved)
    return random_shift(rng, ev, with_moved=with_moved)


# ------------------------------------------------------------------- helpers

class Budget(object):
    """Time budget shared by the phases of one run."""

    def __init__(self, seconds):
        self.start = time.time()
        self.seconds = seconds
        self.end = self.start + seconds

    def left(self):
        return self.end - time.time()

    def done(self):
        return time.time() >= self.end

    def fraction(self):
        return min(1.0, (time.time() - self.start) / self.seconds) if self.seconds else 1.0


class Run(object):
    """Result of a run: best permutation, archive, statistics, trace."""

    def __init__(self, graph, name):
        self.graph = graph
        self.name = name
        self.archive = T.Archive(graph.n)
        self.best_area = INF
        self.best_order = None
        self.counter_start = COUNTER[0]
        self.trace = []                      # (seconds, best area)
        self.start = time.time()
        self.last_checkpoint = self.start
        self.info = {}

    @property
    def evaluations(self):
        return COUNTER[0] - self.counter_start

    def offer(self, ev):
        """Offer the current permutation of an evaluator (archive + best)."""
        self.archive.add(ev.widths(), ev.order)
        self._checkpoint()
        if ev.area < self.best_area:
            self.best_area = ev.area
            self.best_order = list(ev.order)
            self.trace.append((time.time() - self.start, ev.area))
            self._log(ev.area)

    def offer_order(self, order):
        COUNTER[0] += 1
        degs, widths, _ = T.profile(self.graph, order)
        a = T.area(self.graph, order)
        self.archive.add(widths, order)
        self._checkpoint()
        if a < self.best_area:
            self.best_area = a
            self.best_order = list(order)
            self.trace.append((time.time() - self.start, a))
            self._log(a)
        return a

    def _checkpoint(self):
        if CHECKPOINT[0] is not None and time.time() - self.last_checkpoint >= CHECKPOINT_EVERY:
            self.last_checkpoint = time.time()
            CHECKPOINT[0](self)

    def _log(self, area):
        if LOG[0] is not None:
            LOG[0]("%-10s %6.1f s  evaluations %8d  A(p) = %d"
                   % (self.name, time.time() - self.start, self.evaluations, area))

    def summary(self):
        return {"method": self.name, "best_area": self.best_area, "hv": self.archive.hv(),
                "evaluations": self.evaluations, "seconds": time.time() - self.start,
                "width_full": max(T.elimination_degrees(self.graph, self.best_order))
                if self.best_order else None}


def initial_order(graph, kind, rng):
    if kind == "random":
        return T.random_order(graph, rng)
    if kind == "mindeg":
        return T.min_degree_order(graph)
    if kind == "minfill":
        return T.min_fill_order(graph)
    raise ValueError("unknown initial solution %r" % kind)


START = "mindeg"      # greedy start of HC, SA, TS, VNS (min-fill is too slow on dense graphs)


# ----------------------------------------------------------- local search

def hill_climb(ev, rng, budget, run=None, max_evals=None, patience=None, sideways=True,
               move=random_move):
    """First-improvement hill climbing with random moves.  A candidate is
    accepted if it is better (or equal, with sideways=True: moves on plateaus).
    Stops at the time budget, after max_evals evaluations, or after `patience`
    evaluations without a strict improvement."""
    evals = since = accepted = 0
    while not budget.done():
        if max_evals is not None and evals >= max_evals:
            break
        if patience is not None and since >= patience:
            break
        s, e, seg = move(rng, ev)
        limit = ev.area + 1 if sideways else ev.area
        value = ev.evaluate(s, e, seg, limit)
        evals += 1
        since += 1
        if value is not None:
            improved = value < ev.area
            ev.apply(s, e, seg)
            accepted += 1
            if improved:
                since = 0
                if run is not None:
                    run.offer(ev)
            elif run is not None and accepted % 50 == 0:
                run.archive.add(ev.widths(), ev.order)     # plateau states
    if run is not None:
        run.offer(ev)
    return evals


def run_hill_climbing(graph, seconds, seed, start=START, sideways=True):
    rng = random.Random(seed)
    run = Run(graph, "HC-%s" % start)
    ev = Evaluator(graph, initial_order(graph, start, rng))
    run.offer(ev)
    run.info["start_area"] = ev.area
    hill_climb(ev, rng, Budget(seconds), run, sideways=sideways)
    return run


def run_hc_restarts(graph, seconds, seed, start="random", ls_patience=None):
    """Hill climbing with random restarts: a fresh start (random permutation by
    default, or a randomised min-degree construction with start='grasp') is
    climbed until `patience` evaluations bring no strict improvement; then the
    next restart.  The archive and the best permutation are kept over all
    restarts."""
    rng = random.Random(seed)
    run = Run(graph, "HC-restarts")
    n = graph.n
    ls_patience = ls_patience or min(2 * n, 1000)
    budget = Budget(seconds)
    restarts = 0
    while not budget.done():
        order = T.random_order(graph, rng) if start == "random" else grasp_construct(graph, rng)
        ev = Evaluator(graph, order)
        run.offer(ev)
        hill_climb(ev, rng, budget, run, patience=ls_patience)
        restarts += 1
    run.info["restarts"] = restarts
    return run


# ------------------------------------------------------- simulated annealing

def estimate_temperature(ev, rng, samples=100, quantile=0.25, accept=0.5):
    """T0 such that a typical small worsening (the `quantile` of the positive
    differences of random moves) is accepted with probability `accept`.  The
    mean would be dominated by a few very bad long moves."""
    deltas = []
    for _ in range(samples):
        s, e, seg = random_move(rng, ev)
        value = ev.evaluate(s, e, seg)
        if value is not None and value > ev.area:
            deltas.append(value - ev.area)
    deltas.sort()
    typical = deltas[int(quantile * (len(deltas) - 1))] if deltas else 1.0
    return max(1e-3, -typical / math.log(accept))


def simulated_annealing(ev, rng, budget, run=None, t0=None, t_end=0.05, seconds=None):
    """SA with geometric cooling over the (remaining) time budget:
    T(f) = T0 * (T_end / T0)^f, f = elapsed fraction.  Metropolis acceptance:
    a worse candidate with difference D is accepted with probability exp(-D/T),
    implemented with a random threshold so that the evaluation can stop early."""
    t0 = t0 or estimate_temperature(ev, rng)
    start = time.time()
    span = seconds if seconds is not None else max(1e-9, budget.left())
    end = start + span
    evals = accepted = 0
    temp = t0
    current_best = ev.area
    best_order = list(ev.order)
    while True:
        now = time.time()
        if now >= end or budget.done():
            break
        if evals % 64 == 0:
            f = (now - start) / span
            temp = t0 * (t_end / t0) ** f
        s, e, seg = random_move(rng, ev)
        u = rng.random()
        threshold = -temp * math.log(u) if u > 0 else INF
        limit = ev.area + threshold + 1e-9
        value = ev.evaluate(s, e, seg, limit)
        evals += 1
        if value is not None:
            ev.apply(s, e, seg)
            accepted += 1
            if ev.area < current_best:
                current_best = ev.area
                best_order = list(ev.order)
                if run is not None:
                    run.offer(ev)
            elif run is not None and accepted % 50 == 0:
                run.archive.add(ev.widths(), ev.order)
    if ev.area > current_best:                    # return to the best state
        ev.set_order(best_order)
    if run is not None:
        run.offer(ev)
        run.info.setdefault("t0", t0)
        run.info["accepted"] = run.info.get("accepted", 0) + accepted
    return evals


def run_simulated_annealing(graph, seconds, seed, start=START):
    rng = random.Random(seed)
    run = Run(graph, "SA")
    ev = Evaluator(graph, initial_order(graph, start, rng))
    run.offer(ev)
    run.info["start_area"] = ev.area
    budget = Budget(seconds)
    simulated_annealing(ev, rng, budget, run)
    return run


# ---------------------------------------------------------------- tabu search

def run_tabu_search(graph, seconds, seed, start=START, candidates=40, tenure=None):
    """Tabu search: in every iteration evaluate a candidate list of random
    moves and take the best one that does not move a tabu vertex (a vertex
    moved during the last `tenure` iterations), even if it is worse; a tabu
    move is allowed if it gives a new best (aspiration)."""
    rng = random.Random(seed)
    run = Run(graph, "TS")
    ev = Evaluator(graph, initial_order(graph, start, rng))
    run.offer(ev)
    run.info["start_area"] = ev.area
    n = graph.n
    tenure = tenure or max(7, n // 20)
    tabu_until = [0] * n
    budget = Budget(seconds)
    it = evals = 0
    while not budget.done():
        it += 1
        best = None
        for _ in range(candidates):
            s, e, seg, moved = random_move(rng, ev, with_moved=True)
            is_tabu = any(tabu_until[v] > it for v in moved)
            limit = best[0] if best is not None else INF
            if is_tabu:
                limit = min(limit, run.best_area)        # only via aspiration
            value = ev.evaluate(s, e, seg, limit)
            evals += 1
            if value is not None:
                best = (value, s, e, seg, moved)
        if best is None:
            continue
        value, s, e, seg, moved = best
        ev.apply(s, e, seg)
        for v in moved:
            tabu_until[v] = it + tenure
        if ev.area < run.best_area:
            run.offer(ev)
        elif it % 10 == 0:
            run.archive.add(ev.widths(), ev.order)
    run.offer(ev)
    run.info["iterations"] = it
    return run


# ---------------------------------------------------------------------- GRASP

def grasp_construct(graph, rng):
    """Greedy randomized construction: min-degree where the next vertex is
    chosen at random among the vertices whose current degree is at most the
    minimum + slack (slack 0, 1 or 2, chosen at random; restricted candidate
    list)."""
    return T.min_degree_order(graph, rng, slack=rng.choice((0, 1, 2)))


def run_grasp(graph, seconds, seed, ls_patience=None):
    """GRASP: repeat (greedy randomized construction + hill climbing)."""
    rng = random.Random(seed)
    run = Run(graph, "GRASP")
    n = graph.n
    ls_patience = ls_patience or min(3 * n, 1500)
    budget = Budget(seconds)
    rounds = 0
    run.offer_order(T.min_degree_order(graph))
    while not budget.done():
        ev = Evaluator(graph, grasp_construct(graph, rng))
        run.offer(ev)
        hill_climb(ev, rng, budget, run, patience=ls_patience)
        rounds += 1
    run.info["rounds"] = rounds
    return run


# ------------------------------------------------------------------------ VNS

def shake(rng, ev, k):
    """k random shifts (long distances), applied without evaluation."""
    for _ in range(k):
        s, e, seg = random_shift(rng, ev)
        ev.order[s:e + 1] = seg
    ev.set_order(ev.order)


def run_vns(graph, seconds, seed, start=START, k_max=8, ls_patience=None, order=None,
            name="VNS"):
    """Basic VNS: shaking in N_k (k random shifts), local search (hill
    climbing), move or not: back to k = 1 after an improvement, else k + 1.
    `order` (optional) replaces the greedy start solution."""
    rng = random.Random(seed)
    run = Run(graph, name)
    ev = Evaluator(graph, order if order is not None else initial_order(graph, start, rng))
    run.offer(ev)
    run.info["start_area"] = ev.area
    n = graph.n
    ls_patience = ls_patience or min(2 * n, 1000)
    budget = Budget(seconds)
    hill_climb(ev, rng, budget, run, patience=ls_patience)
    best_order, best_area = list(ev.order), ev.area
    k = 1
    rounds = 0
    while not budget.done():
        shake(rng, ev, k)
        hill_climb(ev, rng, budget, run, patience=ls_patience)
        rounds += 1
        if ev.area < best_area:
            best_order, best_area = list(ev.order), ev.area
            k = 1
        else:
            ev.set_order(best_order)
            k = k + 1 if k < k_max else 1
    run.info["rounds"] = rounds
    return run


# --------------------------------------------------------------------- hybrid

def run_hybrid(graph, seconds, seed, starts=4):
    """Hybrid GRASP + SA + VNS: several greedy randomized starts, each improved
    by simulated annealing for a share of the time; the best is intensified
    with VNS-style shaking + hill climbing for the last part of the budget."""
    rng = random.Random(seed)
    run = Run(graph, "Hibrid")
    budget = Budget(seconds)
    run.offer_order(T.min_degree_order(graph))
    sa_share = 0.75 * seconds / starts
    best_order, best_area = None, INF
    for i in range(starts):
        if budget.done():
            break
        order = T.min_degree_order(graph) if i == 0 else grasp_construct(graph, rng)
        ev = Evaluator(graph, order)
        run.offer(ev)
        simulated_annealing(ev, rng, budget, run, seconds=min(sa_share, budget.left()))
        if ev.area < best_area:
            best_order, best_area = list(ev.order), ev.area
    ev = Evaluator(graph, best_order)
    n = graph.n
    k = 1
    while not budget.done():
        shake(rng, ev, k)
        hill_climb(ev, rng, budget, run, patience=min(2 * n, 1000))
        if ev.area < best_area:
            best_order, best_area = list(ev.order), ev.area
            k = 1
        else:
            ev.set_order(best_order)
            k = k + 1 if k < 6 else 1
    return run


# ---------------------------------------------------------- evolutionary (GA)

def order_crossover(rng, p1, p2):
    """OX: a random block of parent 1 keeps its positions; the other vertices
    follow in the order of parent 2."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n + 1), 2))
    child = [None] * n
    child[a:b] = p1[a:b]
    taken = set(p1[a:b])
    fill = [v for v in p2 if v not in taken]
    child[:a] = fill[:a]
    child[b:] = fill[a:]
    return child


def precedence_crossover(rng, p1, p2):
    """PPX: the child takes, step by step, the next unused vertex of a randomly
    chosen parent - every precedence of the child exists in a parent."""
    n = len(p1)
    used = [False] * n
    i1 = i2 = 0
    child = []
    for _ in range(n):
        if rng.random() < 0.5:
            while used[p1[i1]]:
                i1 += 1
            v = p1[i1]
        else:
            while used[p2[i2]]:
                i2 += 1
            v = p2[i2]
        used[v] = True
        child.append(v)
    return child


def run_genetic(graph, seconds, seed, pop_size=20, memetic=True, ls_evals=None,
                mutation_rate=0.3):
    """Steady-state genetic algorithm on permutations: tournament selection,
    order or precedence crossover, shift mutation, optional local search on
    the child (memetic algorithm), replacement of the worst individual."""
    rng = random.Random(seed)
    run = Run(graph, "GA-memetic" if memetic else "GA")
    n = graph.n
    ls_evals = ls_evals or min(n, 200)
    budget = Budget(seconds)
    population = []
    keys = set()

    def add(order, area):
        key = hash(tuple(order))
        if key in keys:
            return False
        population.append((area, order, key))
        keys.add(key)
        return True

    seeds = [T.min_degree_order(graph)]
    while len(seeds) < pop_size and not budget.done():
        seeds.append(grasp_construct(graph, rng) if len(seeds) < 0.8 * pop_size
                     else T.random_order(graph, rng))
    for order in seeds:
        add(order, run.offer_order(order))
    generations = 0
    while not budget.done():
        def tournament():
            picks = rng.sample(population, min(3, len(population)))
            return min(picks, key=lambda x: x[0])[1]
        p1, p2 = tournament(), tournament()
        child = (order_crossover if rng.random() < 0.5 else precedence_crossover)(rng, p1, p2)
        ev = Evaluator(graph, child)
        if rng.random() < mutation_rate:
            for _ in range(rng.randint(1, 3)):
                s, e, seg = random_shift(rng, ev)
                ev.order[s:e + 1] = seg
            ev.set_order(ev.order)
        if memetic:
            hill_climb(ev, rng, budget, run, max_evals=ls_evals)
        run.offer(ev)
        worst = max(range(len(population)), key=lambda i: population[i][0])
        if ev.area < population[worst][0] and hash(tuple(ev.order)) not in keys:
            keys.discard(population[worst][2])
            population.pop(worst)
            add(list(ev.order), ev.area)
        generations += 1
    run.info["children"] = generations
    return run


METHODS = {
    "HC-random": lambda g, sec, seed: run_hill_climbing(g, sec, seed, start="random"),
    "HC": lambda g, sec, seed: run_hill_climbing(g, sec, seed, start=START),
    "HC-restarts": run_hc_restarts,
    "SA": run_simulated_annealing,
    "TS": run_tabu_search,
    "GRASP": run_grasp,
    "VNS": run_vns,
    "Hibrid": run_hybrid,
    "GA": lambda g, sec, seed: run_genetic(g, sec, seed, memetic=False),
    "GA-memetic": lambda g, sec, seed: run_genetic(g, sec, seed, memetic=True),
}
