#!/usr/bin/env python3
# =============================================================================
# Task 1 - Blocked N-Queens with A*
# Model:       state-space search (complete-state formulation) solved with A*
# Variables:   s_r, r = 1..N  (column of the queen in row r; one queen per row)
# Domain:      s_r in F_r = { c in 1..N : (r, c) is not blocked }
# Constraints: s_r != s_k                 (no two queens in the same column)
#              |s_r - s_k| != |r - k|     (no two queens on the same diagonal)
#              (rows are distinct by construction, blocked cells excluded by F_r)
# Objective:   reach a conflict-free state with the minimum number of moves;
#              move = put one queen on another free cell of its row, cost 1;
#              A*: f(s) = g(s) + h(s), proposed h4 = minimum vertex cover of the
#              conflict graph (admissible and consistent)
# Landscape:   prod |F_r| states (e.g. bq_n08_01: 6 322 176); goal states = the
#              solutions; true cost h*(s) = Hamming distance to the nearest
#              solution; h1, h2 overestimate h*, h3 <= h4 <= h*
# =============================================================================
"""Blocked N-Queens solved with A* search (AI 2026/27, Detyra 2, task 1).

Problem (ASP Competition 2009 benchmark "Blocked N-Queens"):
place N queens on an N x N board so that no two queens attack each other
(same row, column or diagonal) and no queen stands on a blocked cell.
Instance format: ASP facts  num(1). ... num(N).  block(R,C).   (1-based; the short form num(N). is also read)
The solution is printed with the same argument order:  queen(R,C).

Search formulation (complete-state formulation, AIMA 3rd ed. 3.2 and 4.1):
  state      tuple s, s[r] = column of the queen in row r; one queen per row,
             always on a free (not blocked) cell
  initial    one queen per row on a free cell ("random" with a seed, or "first")
  actions    move the queen of one row to another free cell of the same row
  step cost  1  (path cost = number of moves)
  goal       no two queens share a column or a diagonal
With an admissible heuristic A* returns a solution that needs the minimum
number of moves from the initial state.

Heuristics.  Conflict graph G(s): one vertex per queen, an edge between two
queens that share a column or a diagonal (attacks are not stopped by other
queens or by blocked cells).
  h0  0                                            uniform-cost baseline
  h1  attacking pairs = |E(G)|                     not admissible
  h2  attacked queens (vertices with degree > 0)   not admissible
  h3  max over columns / diagonals / anti-diagonals
      of (N - number of distinct lines used)       admissible, consistent
  h4  size of a minimum vertex cover of G          admissible, consistent
      (proposed heuristic; h3 <= h4 <= min(h1, h2))

Usage:  python3 blocked_queens_astar.py INSTANCE [-H h0|h1|h2|h3|h4|all]
                                        [--start random|first] [--seed S]
"""

import argparse
import heapq
import itertools
import random
import re
import sys
import time
from collections import deque, namedtuple

# --------------------------------------------------------------- instance I/O

_FACT = re.compile(r"\b(num|block)\s*\(([^()]*)\)")


def parse_instance(text):
    """Return (n, blocks) from ASP facts; blocks = set of 0-based (row, col)."""
    text = re.sub(r"%.*", "", text)  # ASP line comments
    nums = set()
    cells = []
    for name, args in _FACT.findall(text):
        try:
            values = [int(a) for a in args.split(",")]
        except ValueError:
            raise ValueError("non-integer argument in %s(%s)" % (name, args.strip()))
        if name == "num":
            if len(values) != 1:
                raise ValueError("num/1 expects one argument: num(%s)" % args.strip())
            nums.add(values[0])
        else:
            if len(values) != 2:
                raise ValueError("block/2 expects two arguments: block(%s)" % args.strip())
            cells.append((values[0], values[1]))
    if not nums:
        raise ValueError("missing facts num(1). ... num(N).")
    if len(nums) == 1:                  # short form num(N). (own instances)
        n = next(iter(nums))
    elif nums == set(range(1, len(nums) + 1)):   # official form num(1). num(2). ... num(N).
        n = len(nums)
    else:
        raise ValueError("num facts must be num(N). or num(1). ... num(N)., got %s"
                         % sorted(nums))
    if n < 1:
        raise ValueError("N must be at least 1, got %d" % n)
    blocks = set()
    for r, c in cells:
        if not (1 <= r <= n and 1 <= c <= n):
            raise ValueError("block(%d,%d) lies outside the %dx%d board" % (r, c, n, n))
        blocks.add((r - 1, c - 1))
    return n, blocks


def read_instance(path):
    with open(path) as handle:
        return parse_instance(handle.read())


def format_instance(n, blocks, comment=None):
    """ASP facts for an instance (blocks are 0-based, output is 1-based)."""
    lines = []
    if comment:
        lines.extend("% " + line for line in comment.splitlines())
    lines.append(" ".join("num(%d)." % i for i in range(1, n + 1)))
    lines.extend("block(%d,%d)." % (r + 1, c + 1) for r, c in sorted(blocks))
    return "\n".join(lines) + "\n"


def solution_facts(state):
    return " ".join("queen(%d,%d)." % (r + 1, c + 1) for r, c in enumerate(state))


# ------------------------------------------------------------- search problem

class BlockedQueens(object):
    """One queen per row; an action moves one queen to another free cell of its row."""

    def __init__(self, n, blocks=()):
        self.n = n
        self.blocks = frozenset(blocks)
        self.free = tuple(tuple(c for c in range(n) if (r, c) not in self.blocks)
                          for r in range(n))

    def blocked_rows(self):
        """Rows without a free cell (then the instance has no solution)."""
        return [r for r in range(self.n) if not self.free[r]]

    def state_space_size(self):
        size = 1
        for cols in self.free:
            size *= len(cols)
        return size

    def initial_state(self, kind="random", seed=1):
        blocked = self.blocked_rows()
        if blocked:
            raise ValueError("row %d is completely blocked: the instance has no solution"
                             % (blocked[0] + 1))
        if kind == "first":
            return tuple(cols[0] for cols in self.free)
        if kind == "random":
            rng = random.Random(seed)
            return tuple(rng.choice(cols) for cols in self.free)
        raise ValueError("unknown start %r (use 'random' or 'first')" % kind)

    def successors(self, state):
        """Yield (move, child); move = (row, old column, new column), 0-based."""
        for r, old in enumerate(state):
            head, tail = state[:r], state[r + 1:]
            for c in self.free[r]:
                if c != old:
                    yield (r, old, c), head + (c,) + tail

    def is_goal(self, state):
        return is_conflict_free(state)

    def is_solution(self, state):
        """Full check: N queens, one per row, on free cells, no attacks."""
        return (len(state) == self.n
                and all(state[r] in self.free[r] for r in range(self.n))
                and is_conflict_free(state))


def is_conflict_free(state):
    n = len(state)
    return (len(set(state)) == n
            and len(set([r - c for r, c in enumerate(state)])) == n
            and len(set([r + c for r, c in enumerate(state)])) == n)


def conflict_graph(state):
    """Adjacency bitmasks: bit j of adj[i] is set if queens i and j attack each other."""
    n = len(state)
    adj = [0] * n
    for i in range(n):
        ci = state[i]
        for j in range(i + 1, n):
            d = state[j] - ci
            if d == 0 or d == j - i or d == i - j:
                adj[i] |= 1 << j
                adj[j] |= 1 << i
    return adj


def _line_counts(state):
    """Number of queens on every column, diagonal (r-c) and anti-diagonal (r+c)."""
    n = len(state)
    cols = [0] * n
    diag = [0] * (2 * n - 1)
    anti = [0] * (2 * n - 1)
    for r, c in enumerate(state):
        cols[c] += 1
        diag[r - c + n - 1] += 1
        anti[r + c] += 1
    return cols, diag, anti


# ----------------------------------------------------------------- heuristics

def h0_zero(state):
    """h0 = 0: A* becomes uniform-cost search (= BFS for unit costs)."""
    return 0


def h1_attacking_pairs(state):
    """h1 = number of attacking pairs (AIMA 4.1). Not admissible."""
    return sum(k * (k - 1) // 2 for family in _line_counts(state) for k in family if k > 1)


def h2_attacked_queens(state):
    """h2 = number of queens attacked by at least one other queen. Not admissible."""
    n = len(state)
    cols, diag, anti = _line_counts(state)
    return sum(1 for r, c in enumerate(state)
               if cols[c] > 1 or diag[r - c + n - 1] > 1 or anti[r + c] > 1)


def h3_line_excess(state):
    """h3 = max(N - #columns used, N - #diagonals used, N - #anti-diagonals used).

    A line holding k queens forces at least k - 1 of them to move; lines of one
    family are disjoint, so N - (#lines used) queens must move.  Admissible and
    consistent (one move changes each count by at most 1).
    """
    n = len(state)
    return n - min(len(set(state)),
                   len(set([r - c for r, c in enumerate(state)])),
                   len(set([r + c for r, c in enumerate(state)])))


def h4_min_vertex_cover(state):
    """h4 = minimum number of queens that touch every attacking pair.

    Every attacking pair needs at least one of its two queens to move, so the
    queens moved on any path to a goal form a vertex cover of the conflict
    graph.  Exact cost of the relaxed problem "a moved queen can always be put
    on a safe cell".  Admissible and consistent, and h3 <= h4 <= min(h1, h2).
    """
    return min_vertex_cover_size(conflict_graph(state))


def _popcount(x):
    return bin(x).count("1")


def min_vertex_cover_size(adj):
    """Exact size of a minimum vertex cover of a small graph (adjacency bitmasks).

    Branch on a vertex v of maximum degree: either v is in the cover or all its
    neighbours are.  When every degree is <= 2 the graph is a union of paths
    and cycles and the optimum is computed directly.
    """
    memo = {}

    def solve(active):
        if active in memo:
            return memo[active]
        best_v, best_deg = -1, 0
        rest = active
        while rest:
            low = rest & -rest
            rest ^= low
            v = low.bit_length() - 1
            deg = _popcount(adj[v] & active)
            if deg > best_deg:
                best_v, best_deg = v, deg
        if best_deg == 0:
            result = 0
        elif best_deg <= 2:
            result = _cover_paths_and_cycles(adj, active)
        else:
            without_v = active & ~(1 << best_v)
            neighbours = adj[best_v] & active
            result = min(1 + solve(without_v),
                         _popcount(neighbours) + solve(without_v & ~neighbours))
        memo[active] = result
        return result

    return solve((1 << len(adj)) - 1)


def _cover_paths_and_cycles(adj, active):
    """Minimum vertex cover when the induced graph has maximum degree <= 2."""
    total = 0
    unseen = active
    while unseen:
        component = 0
        todo = unseen & -unseen
        while todo:
            low = todo & -todo
            todo ^= low
            component |= low
            todo |= adj[low.bit_length() - 1] & active & ~component
        unseen &= ~component
        vertices = _popcount(component)
        degree_sum = 0
        rest = component
        while rest:
            low = rest & -rest
            rest ^= low
            degree_sum += _popcount(adj[low.bit_length() - 1] & component)
        edges = degree_sum // 2
        # cycle with k vertices needs ceil(k/2), path with k vertices floor(k/2)
        total += (vertices + 1) // 2 if edges == vertices else vertices // 2
    return total


HEURISTICS = (
    ("h0", "zero (uniform-cost search)", h0_zero),
    ("h1", "attacking pairs", h1_attacking_pairs),
    ("h2", "attacked queens", h2_attacked_queens),
    ("h3", "max line excess", h3_line_excess),
    ("h4", "minimum vertex cover", h4_min_vertex_cover),
)
HEURISTIC_BY_KEY = dict((key, (name, function)) for key, name, function in HEURISTICS)
ADMISSIBLE = ("h0", "h3", "h4")


# ------------------------------------------------------------------------- A*

SearchResult = namedtuple(
    "SearchResult",
    "status state moves cost h_start expanded generated reopened max_frontier stored seconds")


def astar(problem, start, heuristic, max_expansions=None, time_limit=None, on_expand=None):
    """A* graph search with f(n) = g(n) + h(n).

    * the goal test is applied when a state is taken from the frontier (this
      is what makes A* optimal with an admissible heuristic);
    * a state is pushed again (re-opened) whenever a cheaper path to it is
      found, so A* stays optimal for admissible but inconsistent heuristics;
    * ties on f are broken towards the smaller h (deeper node), then FIFO.
    status: "solved", "no_solution" (state space exhausted), "limit", "timeout".
    on_expand(f, g, state), if given, is called for every expanded node.
    """
    t0 = time.perf_counter()
    h_cache = {start: heuristic(start)}
    g_score = {start: 0}
    parent = {start: None}
    counter = itertools.count()
    frontier = [(h_cache[start], h_cache[start], next(counter), 0, start)]
    expanded_states = set()
    expanded = generated = reopened = 0
    max_frontier = 1

    def result(status, goal=None):
        moves = _path_to(parent, goal) if goal is not None else None
        return SearchResult(status, goal, moves, None if moves is None else len(moves),
                            h_cache[start], expanded, generated, reopened, max_frontier,
                            len(g_score), time.perf_counter() - t0)

    while frontier:
        _, _, _, g, state = heapq.heappop(frontier)
        if g > g_score[state]:
            continue  # outdated entry, a cheaper path was found later
        if problem.is_goal(state):
            return result("solved", state)
        if max_expansions is not None and expanded >= max_expansions:
            return result("limit")
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            return result("timeout")
        if state in expanded_states:
            reopened += 1
        else:
            expanded_states.add(state)
        if on_expand is not None:
            on_expand(g + h_cache[state], g, state)
        expanded += 1
        child_g = g + 1
        for move, child in problem.successors(state):
            generated += 1
            if child_g < g_score.get(child, child_g + 1):
                g_score[child] = child_g
                parent[child] = (state, move)
                h = h_cache.get(child)
                if h is None:
                    h = h_cache[child] = heuristic(child)
                heapq.heappush(frontier, (child_g + h, h, next(counter), child_g, child))
        if len(frontier) > max_frontier:
            max_frontier = len(frontier)
    return result("no_solution")


def _path_to(parent, state):
    moves = []
    while parent[state] is not None:
        state, move = parent[state]
        moves.append(move)
    moves.reverse()
    return moves


def exact_costs(problem):
    """h*(s) for every state, by BFS from all goal states (moves are reversible).

    Enumerates the whole state space: only for small instances (analysis/tests).
    """
    dist = {}
    queue = deque()
    for state in itertools.product(*problem.free):
        if is_conflict_free(state):
            dist[state] = 0
            queue.append(state)
    while queue:
        state = queue.popleft()
        d = dist[state] + 1
        for _, child in problem.successors(state):
            if child not in dist:
                dist[child] = d
                queue.append(child)
    return dist


def all_solutions(problem):
    """Every solution of the instance, by row-by-row backtracking (independent of A*)."""
    n = problem.n
    solutions = []
    placement = []
    cols, diag, anti = set(), set(), set()

    def place(r):
        if r == n:
            solutions.append(tuple(placement))
            return
        for c in problem.free[r]:
            if c in cols or r - c in diag or r + c in anti:
                continue
            cols.add(c)
            diag.add(r - c)
            anti.add(r + c)
            placement.append(c)
            place(r + 1)
            placement.pop()
            cols.discard(c)
            diag.discard(r - c)
            anti.discard(r + c)

    place(0)
    return solutions


def optimal_cost(problem, state, solutions=None):
    """h*(state) = minimum Hamming distance from state to a solution.

    In an optimal path no queen moves twice (two moves of the same queen can
    be replaced by one), so the minimum number of moves equals the number of
    rows in which the state differs from the closest solution.  Independent of
    A*; used to check the optimality of the A* results.  None if unsolvable.
    """
    if solutions is None:
        solutions = all_solutions(problem)
    if not solutions:
        return None
    return min(sum(1 for a, b in zip(state, g) if a != b) for g in solutions)


# ------------------------------------------------------------------------ CLI

def board_lines(problem, state=None):
    """Q = queen, # = blocked cell, . = free cell."""
    rows = []
    for r in range(problem.n):
        cells = []
        for c in range(problem.n):
            if state is not None and state[r] == c:
                cells.append("Q")
            elif (r, c) in problem.blocks:
                cells.append("#")
            else:
                cells.append(".")
        rows.append(" ".join(cells))
    return rows


def format_moves(moves):
    return ["row %d: column %d -> %d" % (r + 1, a + 1, b + 1) for r, a, b in moves]


def _print_result(key, res):
    name = HEURISTIC_BY_KEY[key][0]
    cost = "-" if res.cost is None else str(res.cost)
    print("%-3s %-27s %-11s %4s %8d %10d %11d %8d %8.2f"
          % (key, name, res.status, cost, res.h_start, res.expanded, res.generated,
             res.reopened, res.seconds))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Solve a Blocked N-Queens instance (ASP facts num(N). block(R,C).) with A*.")
    parser.add_argument("instance", help="instance file")
    parser.add_argument("-H", "--heuristic", default="h4",
                        choices=[key for key, _, _ in HEURISTICS] + ["all"],
                        help="heuristic (default h4); 'all' runs and compares h0..h4")
    parser.add_argument("--start", default="random", choices=("random", "first"),
                        help="initial state: random free cell per row (default) "
                             "or the first free cell of every row")
    parser.add_argument("--seed", type=int, default=1, help="seed for --start random (default 1)")
    parser.add_argument("--max-expansions", type=int, default=2000000,
                        help="stop a run after this many expansions (default 2000000)")
    parser.add_argument("--time-limit", type=float, default=600.0,
                        help="stop a run after this many seconds (default 600)")
    args = parser.parse_args(argv)

    try:
        n, blocks = read_instance(args.instance)
        problem = BlockedQueens(n, blocks)
        start = problem.initial_state(args.start, args.seed)
    except (OSError, ValueError) as err:
        print("error: %s" % err, file=sys.stderr)
        return 2

    seed_text = " (seed %d)" % args.seed if args.start == "random" else ""
    print("Instance: %s  N=%d, %d blocked cells, %d states"
          % (args.instance, n, len(blocks), problem.state_space_size()))
    print("Start:    %s%s, %d attacking pairs" % (args.start, seed_text, h1_attacking_pairs(start)))
    for line in board_lines(problem, start):
        print("  " + line)
    print()

    keys = [key for key, _, _ in HEURISTICS] if args.heuristic == "all" else [args.heuristic]
    print("%-3s %-27s %-11s %4s %8s %10s %11s %8s %8s"
          % ("h", "heuristic", "status", "cost", "h(start)", "expanded", "generated",
             "reopened", "seconds"))
    results = {}
    for key in keys:
        results[key] = astar(problem, start, HEURISTIC_BY_KEY[key][1],
                             args.max_expansions, args.time_limit)
        _print_result(key, results[key])

    solved = [key for key in ("h4", "h3", "h0", "h1", "h2")
              if key in results and results[key].status == "solved"]
    if not solved:
        statuses = set(res.status for res in results.values())
        if statuses == {"no_solution"}:
            print("\nThe whole state space was searched: the instance has no solution.")
        else:
            print("\nNo solution found within the limits.")
        return 1

    best = results[solved[0]]
    optimal = solved[0] in ADMISSIBLE
    print("\nSolution from %s (%d moves%s):"
          % (solved[0], best.cost, ", minimum" if optimal else ", not guaranteed minimal"))
    for i, text in enumerate(format_moves(best.moves), 1):
        print("  %2d. %s" % (i, text))
    for line in board_lines(problem, best.state):
        print("  " + line)
    print(solution_facts(best.state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
