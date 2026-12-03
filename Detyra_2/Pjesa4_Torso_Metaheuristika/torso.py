#!/usr/bin/env python3
# =============================================================================
# Task 4 - Torso Decompositions (ESA SpOC 3), metaheuristics
# Model:       bi-objective combinatorial optimisation over a permutation and a
#              threshold; official scoring = pygmo hypervolume (combine_scores)
# Variables:   x = [p_1, ..., p_n, t]
# Domain:      p = permutation of {0, ..., n-1}, t in {0, ..., n-1}
# Constraints: no repeated node in p; the whole permutation must have width
#              <= 500 (else every point gets width 501); at most 20 vectors
# Objective:   minimise (width, t): width W_t = max outdegree of the torso (last
#              n - t nodes) after the fill-in edges, t small = large torso;
#              score = -HV of the (W_t, t) points, reference point (n, n)
#              (lower is better). Search scalarisation: minimise
#              A(p) = sum_t W_t, because HV(p) = n^2 - A(p)
# Landscape:   n! * n vectors (easy: about 10^3666); neighbourhood = random
#              shift (move one node) / swap; large plateaus (most moves keep the
#              suffix maxima), many local optima; one evaluation costs a full
#              elimination game (expensive on the dense hard graph)
# =============================================================================
"""Torso decompositions (ESA SpOC 3, challenge 1) - problem model.

AI 2026/27, Detyra 2, task 4.  Definition from the official README of the
challenge (github.com/esa/SpOC3, "Challenge 1 Torso Decompositions"):

  G = (V, E) undirected connected graph, V = {0, ..., n-1}, given as edge list.
  Decision vector x = [p_1, ..., p_n, t]: a permutation p of V and a threshold
  t in {0, ..., n-1}.
  The permutation orients every edge from the earlier to the later vertex.
  Scanning p from left to right, whenever a vertex u has two outgoing edges
  to v and w that are not yet adjacent, the edge {v, w} is inserted (oriented
  along p).  This is the elimination game: the outdegree of u in the filled
  graph is its number of neighbours at the moment it is eliminated.
  The last n - t vertices of p form the torso.  Objectives:
    1. maximise the size of the torso, n - t (i.e. minimise t);
    2. minimise the width of the torso, the maximum outdegree of a torso
       vertex (new edges included).
  If the width of the whole permutation (all vertices) exceeds 500, the
  solution is scored as if its width were 501.  A submission contains up to
  20 decision vectors and is scored with the hypervolume indicator.

Scoring (official UDP graph_torso_udp + combine_scores of the challenge, given to
us on 3 Dec 2026): the fitness of a vector is [width, t] (both minimised; width
501 if the whole permutation is wider than 500, [501, n] for a repeated node),
and the leaderboard score of a submission is

    score = - HV(fitness points, reference point (n, n))      (pygmo hypervolume)

i.e. a point (width w, threshold t) dominates [w, n] x [t, n]; the score is
negative and lower is better.  No normalisation.  For readability the code also
reports HV / n^2 in [0, 1] ("normalised HV").

For one permutation p with outdegrees d_0, ..., d_{n-1} (0-based positions),
the width for threshold t is the suffix maximum W_t = max(d_t, ..., d_{n-1}),
and the hypervolume of its n points (W_t, t), t = 0..n-1, is

    HV(p) = sum_t (n - W_t) = n^2 - A(p),    A(p) = W_0 + W_1 + ... + W_{n-1}.

The metaheuristics minimise A(p); every evaluated permutation is offered to an
archive that keeps, for every width, the smallest t (largest torso) found.
"""

import argparse
import heapq
import json
import lzma
import math
import os
import random
import sys

if hasattr(int, "bit_count"):            # Python >= 3.10
    popcount = int.bit_count
else:                                    # Python 3.6 - 3.9
    def popcount(x):
        return bin(x).count("1")

CHALLENGE_ID = "spoc-3-torso-decompositions"
PROBLEM_IDS = {"easy": "small-graph", "medium": "medium-graph", "hard": "large-graph"}
MAX_WIDTH = 500              # larger widths of the whole permutation are scored as ...
PENALTY_WIDTH = 501          # ... this value
REFERENCE_WIDTH = 501        # widths >= this are penalty values (not part of a front)
MAX_VECTORS = 20             # decision vectors per submission
INFINITE = 1 << 62


# --------------------------------------------------------------------- graphs

class Graph(object):
    """Undirected simple graph, vertices 0..n-1, adjacency as bit sets (ints)."""

    def __init__(self, n, edges, name=""):
        if n < 1:
            raise ValueError("a graph needs at least one vertex")
        adj = [0] * n
        for u, v in edges:
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError("edge (%d, %d) outside 0..%d" % (u, v, n - 1))
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        self.n = n
        self.adj = adj
        self.name = name
        self.degree = [popcount(a) for a in adj]
        self.m = sum(self.degree) // 2
        self.full = (1 << n) - 1

    def edges(self):
        return [(u, v) for u in range(self.n) for v in bits(self.adj[u]) if u < v]


def bits(x):
    """Indices of the set bits of x, increasing."""
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def read_graph(path):
    """Edge list as in the challenge (one edge 'u v' per line, vertices 0..n-1,
    n - 1 = largest number), or PACE .gr ('p tw <n> <m>' line, 1-based).
    Lines starting with c, # or % are comments; .xz files are decompressed."""
    opener = lzma.open if path.endswith(".xz") else open
    n, edges, pace = None, [], False
    with opener(path, "rt") as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line[0] in "c#%":
                continue
            parts = line.split()
            if parts[0] == "p":
                if len(parts) < 3:
                    raise ValueError("line %d: expected 'p tw <n> <m>'" % number)
                n, pace = int(parts[2]), True
                continue
            if len(parts) < 2:
                raise ValueError("line %d: expected an edge 'u v'" % number)
            edges.append((int(parts[0]), int(parts[1])))
    if pace:
        edges = [(u - 1, v - 1) for u, v in edges]
    else:
        if not edges:
            raise ValueError("no edges in %s" % path)
        n = max(max(u, v) for u, v in edges) + 1
    return Graph(n, edges, os.path.basename(path).split(".")[0])


def write_edge_list(graph, path):
    with open(path, "w") as handle:
        for u, v in graph.edges():
            handle.write("%d %d\n" % (u, v))


def read_treewidth(td_path):
    """Width of a PACE tree decomposition ('s td <bags> <largest bag> <n>')."""
    opener = lzma.open if td_path.endswith(".xz") else open
    with opener(td_path, "rt") as handle:
        for line in handle:
            if line.startswith("s "):
                return int(line.split()[3]) - 1
    raise ValueError("no 's td' line in %s" % td_path)


def random_graph(n, p, rng, name="random"):
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
    return Graph(n, edges, name)


# ----------------------------------------------------------------- evaluation

def elimination_degrees(graph, order):
    """Outdegree of every vertex of the order in the filled graph (= number of
    its neighbours when it is eliminated), in the order of the permutation."""
    adj = list(graph.adj)
    alive = graph.full
    degs = []
    for v in order:
        alive ^= 1 << v
        nb = adj[v] & alive
        d = popcount(nb)
        degs.append(d)
        if d > 1:
            rest = nb
            while rest:
                low = rest & -rest
                adj[low.bit_length() - 1] |= nb
                rest ^= low
    return degs


def torso_widths(degs):
    """W_t = width of the torso for threshold t (t = 0..n-1): the suffix maxima
    of the outdegrees; all 501 if the whole permutation is wider than 500."""
    n = len(degs)
    widths = [0] * n
    w = 0
    for i in range(n - 1, -1, -1):
        if degs[i] > w:
            w = degs[i]
        widths[i] = w
    if n and widths[0] > MAX_WIDTH:
        return [PENALTY_WIDTH] * n
    return widths


def profile(graph, order):
    """(outdegrees, torso widths W_0..W_{n-1}, A(p) = sum of the widths)."""
    degs = elimination_degrees(graph, order)
    widths = torso_widths(degs)
    return degs, widths, sum(widths)


def area(graph, order, limit=None):
    """Search cost: A(p) = W_0 + ... + W_{n-1} (lower is better).  If the whole
    permutation is wider than 500 (scored as width 501, dominated by every feasible permutation), the
    cost is 501 n + (n - k), k = position of the first vertex with outdegree
    > 500 - larger than every feasible cost, but graded so that the search can
    move towards feasible permutations.  If `limit` is given, None is returned
    whenever the cost is >= limit; the elimination stops early because after
    position k the sum over t <= k of max(d_t..d_k) is a lower bound (kept with
    a monotonic stack)."""
    n = graph.n
    limit = INFINITE if limit is None else limit
    penalty = n * PENALTY_WIDTH
    adj = list(graph.adj)
    alive = graph.full
    values, counts = [], []
    total = 0                 # sum over t <= k of max(d_t, ..., d_k)
    for k in range(n):
        v = order[k]
        alive ^= 1 << v
        nb = adj[v] & alive
        d = popcount(nb)
        if d > MAX_WIDTH:
            value = penalty + (n - k)
            return value if value < limit else None
        c = 1
        while values and values[-1] <= d:
            total -= values.pop() * counts[-1]
            c += counts.pop()
        values.append(d)
        counts.append(c)
        total += d * c
        if total >= limit:
            return None
        if d > 1:
            rest = nb
            while rest:
                low = rest & -rest
                adj[low.bit_length() - 1] |= nb
                rest ^= low
    return total if total < limit else None


def check_decision_vector(graph, x):
    n = graph.n
    if len(x) != n + 1:
        raise ValueError("a decision vector has n + 1 = %d entries, got %d" % (n + 1, len(x)))
    if any(int(v) != v for v in x):
        raise ValueError("a decision vector contains integers only")
    order = [int(v) for v in x[:n]]
    t = int(x[n])
    if sorted(order) != list(range(n)):
        raise ValueError("the first n entries must be a permutation of 0..%d" % (n - 1))
    if not 0 <= t <= n - 1:
        raise ValueError("t must be in 0..%d, got %d" % (n - 1, t))
    return order, t


def evaluate(graph, x):
    """(torso size, torso width) of a decision vector x = [p_1..p_n, t]."""
    order, t = check_decision_vector(graph, x)
    widths = torso_widths(elimination_degrees(graph, order))
    return graph.n - t, widths[t]


def torso(graph, order, t):
    """Torso graph: the last n - t vertices with the edges they have after the
    first t vertices were eliminated: {vertex: adjacency bit set}."""
    adj = list(graph.adj)
    alive = graph.full
    for i in range(t):
        v = order[i]
        alive ^= 1 << v
        nb = adj[v] & alive
        rest = nb
        while rest:
            low = rest & -rest
            adj[low.bit_length() - 1] |= nb
            rest ^= low
    return dict((v, adj[v] & alive & ~(1 << v)) for v in bits(alive))


def log10_factorial(n):
    return math.lgamma(n + 1) / math.log(10)


# ---------------------------------------------------------- fronts and score

def front_points(widths):
    """Non-dominated points (t, width) of one permutation: for every width the
    smallest t.  Points with the penalty width add nothing and are left out."""
    points = []
    for t, w in enumerate(widths):
        if (t == 0 or w < widths[t - 1]) and w < REFERENCE_WIDTH:
            points.append((t, w))
    return points


def hypervolume(points, n, ref=None):
    """Hypervolume of points (t, width, ...) - both minimised - for the
    reference point (width ref, t n); the official reference is (n, n), the
    default.  A point (t, w) dominates [w, ref] x [t, n], area (n - t)(ref - w)."""
    ref = n if ref is None else ref
    best = {}
    for p in points:
        t, w = p[0], p[1]
        if 0 <= t < n and w < ref and w < best.get(t, ref):
            best[t] = w
    total, current = 0, ref
    for t in range(n):                 # strip [t, t+1): best width with threshold <= t
        w = best.get(t)
        if w is not None and w < current:
            current = w
        total += ref - current
    return total


def normalised_hv(points, n):
    """HV / n^2 in [0, 1] (official reference point (n, n))."""
    return hypervolume(points, n) / float(n * n)


def official_score(points, n):
    """Leaderboard score of the official combine_scores: -HV with reference (n, n)."""
    return -hypervolume(points, n)


def best_subset(points, n, k, ref=None):
    """At most k points (t, w) of a front with the largest hypervolume (exact
    dynamic programme) - the platform accepts at most 20 decision vectors."""
    ref = n if ref is None else ref
    pts = sorted(set((p[0], p[1]) for p in points if p[1] < ref))   # increasing t
    pts = [p for i, p in enumerate(pts) if all(q[1] > p[1] for q in pts[:i])]
    m = len(pts)
    if m <= k:
        return pts
    # g[c][j]: best hypervolume of the strips [t_j, n) using c points, the first
    # (smallest t) being j:  g[1][j] = (n - t_j)(ref - w_j),
    # g[c][j] = max_{l > j} (t_l - t_j)(ref - w_j) + g[c-1][l]
    g = [[-1] * m for _ in range(k + 1)]
    nxt = [[None] * m for _ in range(k + 1)]
    for j in range(m):
        g[1][j] = (n - pts[j][0]) * (ref - pts[j][1])
    for c in range(2, k + 1):
        for j in range(m):
            for l in range(j + 1, m):
                if g[c - 1][l] < 0:
                    continue
                value = (pts[l][0] - pts[j][0]) * (ref - pts[j][1]) + g[c - 1][l]
                if value > g[c][j]:
                    g[c][j], nxt[c][j] = value, l
    c, j = max(((c, j) for c in range(1, k + 1) for j in range(m)),
               key=lambda cj: g[cj[0]][cj[1]])
    chosen = []
    while j is not None:
        chosen.append(pts[j])
        j, c = nxt[c][j], c - 1
    return chosen


class Archive(object):
    """Pareto front of everything seen: for every torso width w, the smallest
    t (largest torso) and its permutation."""

    def __init__(self, n):
        self.n = n
        self.levels = {}            # width -> (t, order)

    def add(self, widths, order):
        """Offer all points of one permutation (its torso widths W_0..W_{n-1})."""
        frozen = None
        changed = False
        for t, w in enumerate(widths):
            if t and w >= widths[t - 1]:
                continue
            if w >= REFERENCE_WIDTH:
                continue
            old = self.levels.get(w)
            if old is None or t < old[0]:
                if frozen is None:
                    frozen = tuple(order)
                self.levels[w] = (t, frozen)
                changed = True
        return changed

    def merge(self, other):
        for w, (t, order) in other.levels.items():
            old = self.levels.get(w)
            if old is None or t < old[0]:
                self.levels[w] = (t, order)

    def points(self):
        """Non-dominated (t, width, order), increasing t (decreasing width)."""
        out = []
        best_t = self.n
        for w in sorted(self.levels):
            t, order = self.levels[w]
            if t < best_t:
                out.append((t, w, order))
                best_t = t
        out.reverse()
        return out

    def hv(self):
        return normalised_hv(self.points(), self.n)

    def selected(self, k=MAX_VECTORS):
        """The at most k points with the largest hypervolume."""
        points = self.points()
        keep = set(best_subset(points, self.n, k))
        return [p for p in points if (p[0], p[1]) in keep]

    def hv_selected(self, k=MAX_VECTORS):
        return normalised_hv(self.selected(k), self.n)

    def score(self, k=MAX_VECTORS):
        """Official score (-HV, reference (n, n)) of the at most k selected points."""
        return official_score(self.selected(k), self.n)

    def decision_vectors(self, k=MAX_VECTORS):
        return [list(order) + [t] for t, _, order in self.selected(k)]


# ------------------------------------------------------------------ heuristics

def random_order(graph, rng):
    order = list(range(graph.n))
    rng.shuffle(order)
    return order


def min_degree_order(graph, rng=None, slack=0):
    """Greedy: eliminate a vertex of minimum current degree.  rng: random
    choice among the candidates (else the smallest index); slack > 0: random
    vertex with degree <= minimum + slack (randomised greedy for GRASP)."""
    n = graph.n
    adj = list(graph.adj)
    alive = graph.full
    deg = list(graph.degree)
    buckets = {}
    for v in range(n):
        buckets.setdefault(deg[v], set()).add(v)
    low = min(buckets)
    order = []
    for _ in range(n):
        while not buckets.get(low):
            low += 1
        if rng is None:
            v = min(buckets[low])
        else:
            candidates = []
            for d in range(low, low + slack + 1):
                if buckets.get(d):
                    candidates.extend(buckets[d])
            v = candidates[rng.randrange(len(candidates))] if slack else \
                rng.choice(sorted(buckets[low]))
        buckets[deg[v]].discard(v)
        alive ^= 1 << v
        order.append(v)
        nb = adj[v] & alive
        for u in bits(nb):
            adj[u] |= nb
            new = popcount(adj[u] & alive) - 1          # adj[u] now contains u
            if new != deg[u]:
                buckets[deg[u]].discard(u)
                deg[u] = new
                buckets.setdefault(new, set()).add(u)
                if new < low:
                    low = new
    return order


def fill_in(adj, alive, v):
    """Number of non-adjacent pairs among the current neighbours of v."""
    nb = adj[v] & alive & ~(1 << v)
    missing = 0
    for a in bits(nb):
        missing += popcount(nb & ~adj[a] & ~(1 << a))
    return missing // 2


def min_fill_order(graph, rng=None, rcl=1):
    """Greedy: eliminate a vertex whose elimination adds the fewest fill edges
    (ties: smaller current degree, then random if rng is given, else smaller
    index).  rcl > 1: random vertex among the rcl best (GRASP).
    Incremental: the neighbours of the eliminated vertex are recomputed; any
    other vertex adjacent to both ends of a new fill edge has one missing pair
    less."""
    n = graph.n
    adj = list(graph.adj)
    alive = graph.full
    fill = [fill_in(adj, alive, v) for v in range(n)]
    deg = list(graph.degree)
    tie = [rng.random() if rng is not None else 0.0 for _ in range(n)]
    stamp = [0] * n
    heap = [(fill[v], deg[v], tie[v], v, 0) for v in range(n)]
    heapq.heapify(heap)
    order = []
    while len(order) < n:
        picked = []
        while len(picked) < rcl and heap:
            entry = heapq.heappop(heap)
            v = entry[3]
            if alive >> v & 1 and entry[4] == stamp[v]:
                picked.append(entry)
        if rcl > 1 and len(picked) > 1:
            choice = picked.pop(rng.randrange(len(picked)))
            for entry in picked:
                heapq.heappush(heap, entry)
        else:
            choice = picked[0]
        v = choice[3]
        alive ^= 1 << v
        order.append(v)
        nb = adj[v] & alive
        new_edges = []
        for a in bits(nb):
            later = nb & ~adj[a] & ~((1 << (a + 1)) - 1)        # b > a, not adjacent
            for b in bits(later):
                new_edges.append((a, b))
        for u in bits(nb):
            adj[u] |= nb
        changed = set(bits(nb))
        for a, b in new_edges:
            for w in bits(adj[a] & adj[b] & alive & ~nb):
                fill[w] -= 1
                changed.add(w)
        for u in changed:
            if nb >> u & 1:
                fill[u] = fill_in(adj, alive, u)
                deg[u] = popcount(adj[u] & alive & ~(1 << u))
            stamp[u] += 1
            heapq.heappush(heap, (fill[u], deg[u], tie[u], u, stamp[u]))
    return order


# -------------------------------------------------------------------- exact

def exact_widths(graph, max_n=20):
    """Optimal torso widths W*_t, t = 0..n-1, by dynamic programming over the
    set R of eliminated vertices:
        g(V) = 0,  g(R) = min_{v not in R} max(q(R, v), g(R + v)),
    where q(R, v) is the outdegree of v when it is eliminated right after the
    vertices of R (it depends on the set R only), g(R) is the best width of a
    torso V - R, and W*_t = min_{|R| = t} g(R).  g(empty) is the treewidth.
    2^n subsets: small graphs only."""
    n = graph.n
    if n > max_n:
        raise ValueError("exact_widths is meant for n <= %d" % max_n)
    adj = graph.adj
    full = (1 << n) - 1
    inf = n + 1
    g = bytearray([inf]) * (full + 1)
    g[full] = 0
    best = [inf] * n
    for r in range(full - 1, -1, -1):
        value = inf
        rest = full & ~r
        while rest:
            low = rest & -rest
            rest ^= low
            gr = g[r | low]
            if gr >= value:
                continue
            comp, frontier = low, adj[low.bit_length() - 1] & r
            while frontier:                         # part of R reachable from v
                comp |= frontier
                new = 0
                for u in bits(frontier):
                    new |= adj[u]
                frontier = new & r & ~comp
            neighbourhood = 0
            for u in bits(comp):
                neighbourhood |= adj[u]
            q = popcount(neighbourhood & ~r & ~low)
            candidate = gr if gr > q else q
            if candidate < value:
                value = candidate
        g[r] = value
        k = popcount(r)
        if value < best[k]:
            best[k] = value
    return best


# ---------------------------------------------------------------------- JSON

def submission(problem_id, decision_vectors, name="", description=""):
    """Submission file content as in the README / submission helper of the
    challenge: a list with one object; 'decisionVector' holds up to 20
    decision vectors [p_1, ..., p_n, t]."""
    if not 1 <= len(decision_vectors) <= MAX_VECTORS:
        raise ValueError("a submission holds 1..%d decision vectors" % MAX_VECTORS)
    return [{"decisionVector": [[int(v) for v in x] for x in decision_vectors],
             "problem": problem_id, "challenge": CHALLENGE_ID,
             "name": name, "description": description}]


def write_submission(path, problem_id, decision_vectors, name="", description=""):
    with open(path, "w") as handle:
        json.dump(submission(problem_id, decision_vectors, name, description), handle)


def read_submission(path):
    """Decision vectors of the first entry of a submission file."""
    with open(path) as handle:
        data = json.load(handle)
    if isinstance(data, list):
        data = data[0]
    vectors = data["decisionVector"]
    if vectors and not isinstance(vectors[0], list):
        vectors = [vectors]
    return vectors


def score_submission(graph, vectors):
    """Points (size, width) and normalised hypervolume of decision vectors."""
    if len(vectors) > MAX_VECTORS:
        raise ValueError("at most %d decision vectors are allowed" % MAX_VECTORS)
    points = [evaluate(graph, x) for x in vectors]
    return points, normalised_hv([(graph.n - s, w) for s, w in points], graph.n)


def official_submission_score(graph, vectors):
    """Official leaderboard score (-HV, reference (n, n)) of decision vectors."""
    points = [evaluate(graph, x) for x in vectors]
    return official_score([(graph.n - s, w) for s, w in points], graph.n)


# ----------------------------------------------------------------------- CLI

def describe_front(points, n, limit=12):
    lines = ["%8s %8s %8s" % ("size", "width", "t")]
    shown = points if len(points) <= limit else points[:limit // 2] + [None] + \
        points[-(limit - limit // 2):]
    for p in shown:
        lines.append("%8s" % "..." if p is None else "%8d %8d %8d" % (n - p[0], p[1], p[0]))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Torso decompositions: greedy heuristics and evaluation of submissions.")
    parser.add_argument("graph", help="graph: edge list (challenge format) or PACE .gr(.xz)")
    parser.add_argument("--greedy", choices=("mindeg", "minfill", "random"), default="mindeg",
                        help="construction heuristic (default mindeg)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluate", metavar="JSON", help="evaluate a submission file instead")
    parser.add_argument("--write", metavar="JSON", help="write the greedy front as a submission")
    parser.add_argument("--problem", default="small-graph",
                        help="problem id for --write (small-graph, medium-graph, large-graph)")
    args = parser.parse_args(argv)
    try:
        graph = read_graph(args.graph)
    except (OSError, ValueError) as err:
        print("error: %s" % err, file=sys.stderr)
        return 2
    n = graph.n
    print("Graph %s: n = %d, m = %d, decision vectors n! * n ~ 10^%d"
          % (graph.name, n, graph.m, int(log10_factorial(n) + math.log10(n))))
    if args.evaluate:
        try:
            points, hv = score_submission(graph, read_submission(args.evaluate))
        except (OSError, ValueError, KeyError) as err:
            print("error: %s" % err, file=sys.stderr)
            return 2
        score = official_score([(n - s, w) for s, w in points], n)
        print("%d decision vectors, official score %d (= -HV, reference (n, n)); "
              "normalised HV/n^2 %.6f" % (len(points), score, hv))
        front = sorted(set((n - s, w) for s, w in points))
        print("\n".join(describe_front(front, n)))
        return 0
    rng = random.Random(args.seed)
    order = {"mindeg": lambda: min_degree_order(graph),
             "minfill": lambda: min_fill_order(graph),
             "random": lambda: random_order(graph, rng)}[args.greedy]()
    degs, widths, a = profile(graph, order)
    archive = Archive(n)
    archive.add(widths, order)
    print("%s ordering: width of the whole permutation %d, A(p) = %d, normalised "
          "hypervolume %.6f (%d front points, best %d: %.6f)"
          % (args.greedy, max(degs), a, archive.hv(), len(archive.points()),
             MAX_VECTORS, archive.hv_selected()))
    print("\n".join(describe_front(archive.points(), n)))
    if args.write:
        vectors = archive.decision_vectors()
        write_submission(args.write, args.problem, vectors, name="%s greedy" % args.greedy)
        print("written: %s (%d decision vectors)" % (args.write, len(vectors)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
