#!/usr/bin/env python3
# =============================================================================
# Task 3 - Killer Sudoku as a CSP
# Model:       constraint satisfaction problem (backtracking, FC, MAC, min-conflicts)
# Variables:   X[r,c], r, c = 1..9   (81 cells)
# Domain:      X[r,c] in {1, ..., 9}  (a single value for a given digit)
# Constraints: AllDifferent on every row, column and 3x3 box
#              for every cage K with sum S: sum of X over K = S, AllDifferent(K)
#              implied "rule of 45": cells of a unit outside its whole cages
#              sum to 45 - (sums of those cages)
# Objective:   none (satisfaction): find the solution (and prove it is unique)
# Landscape:   9^81 complete assignments; search tree pruned by propagation
#              (GAC of cages + AllDifferent) and ordered by MRV / LCV;
#              for min-conflicts: cost = number of violated constraints, many
#              local minima (fails on 9x9)
# =============================================================================
"""Killer Sudoku as a constraint satisfaction problem (AI 2026/27, Detyra 2, task 3).

Rules (https://sudoku.com/killer): fill the 9 x 9 grid with the digits 1-9 so
that every row, column and 3 x 3 box contains every digit once.  The grid is
divided into cages (groups of cells drawn with dashed lines); the digits of a
cage add up to the number written in the cage, and no digit repeats in a cage.

CSP (AIMA 3rd ed., chapter 6):
  variables    X_{r,c}, one per cell (81)
  domains      D_{r,c} = {1, ..., 9}
  constraints  AllDifferent for every row, column and box (27 constraints);
               for every cage K with total S_K:  AllDifferent(K) and sum(K) = S_K
  optional     implied constraints ("rule of 45"): for a row, column or box U, the
               cells of U that are not in a cage lying completely inside U add up
               to 45 minus the totals of those cages

Solvers (class Solver):
  bt   chronological backtracking with consistency checks (AIMA fig. 6.5)
  fc   backtracking with forward checking (AIMA 6.3.2)
  mac  backtracking that maintains consistency after every assignment (MAC):
       generalized arc consistency (GAC) of every cage constraint, computed
       exactly with a dynamic program over the set of digits already used in
       the cage (at most 2^9 = 512 states), and for the rows, columns and boxes
         alldiff="binary": arc consistency of the binary != constraints, or
         alldiff="global": GAC of AllDifferent with Regin's matching algorithm
  variable order: static (row by row), MRV with the degree heuristic as
  tie-break (mrv), or MRV with ties broken by row order (mrv_row);
  value order: increasing or least-constraining value (LCV)
min_conflicts(): local search with the min-conflicts heuristic (AIMA 6.4).

Puzzle file ('#' starts a comment):
  cages            9 lines of 9 symbols; cells with the same symbol form a cage
  AABBCCDDE
  ...
  sums             one line per cage, "A 3" or "A=3" (several "X=n" per line allowed)
  A 3
  ...
  givens           optional: 9 lines of digits, '.' or '0' for an empty cell
4 x 4 puzzles (2 x 2 boxes, digits 1-4) use 4 symbols per line.

Usage:  python3 killer_sudoku.py PUZZLE [-a bt|fc|mac] [--alldiff binary|global]
                                 [--order static|mrv] [--values asc|lcv] [--implied]
                                 [--count N] [--compare] [--min-conflicts]
"""

import argparse
import itertools
import random
import re
import sys
import time
from collections import namedtuple

SYMBOLS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"
           "abcdefghijklmnopqrstuvwxyz"
           "0123456789")


def min_sum(k):
    """Smallest total of k distinct positive digits: 1 + 2 + ... + k."""
    return k * (k + 1) // 2


def max_sum(k, n):
    """Largest total of k distinct digits from 1..n."""
    return k * n - k * (k - 1) // 2


def combinations_for(total, k, n=9):
    """All sets of k distinct digits 1..n with the given total (sorted tuples)."""
    return [c for c in itertools.combinations(range(1, n + 1), k) if sum(c) == total]


def cell_name(cell, n):
    return "R%dC%d" % (cell // n + 1, cell % n + 1)


def neighbours(cell, n):
    r, c = divmod(cell, n)
    if r > 0:
        yield cell - n
    if r < n - 1:
        yield cell + n
    if c > 0:
        yield cell - 1
    if c < n - 1:
        yield cell + 1


def is_connected(cells, n):
    cells = set(cells)
    start = next(iter(cells))
    seen = {start}
    todo = [start]
    while todo:
        c = todo.pop()
        for d in neighbours(c, n):
            if d in cells and d not in seen:
                seen.add(d)
                todo.append(d)
    return len(seen) == len(cells)


# ------------------------------------------------------------------ puzzles

class Puzzle(object):
    """A Killer Sudoku instance.  Cells are numbered r*n + c (0-based)."""

    def __init__(self, box, cages, givens=None, name=""):
        self.box = box
        self.n = box * box
        self.size = self.n * self.n
        self.cages = [(int(total), tuple(sorted(cells))) for total, cells in cages]
        self.givens = dict(givens or {})
        self.name = name

    def cage_index(self):
        owner = [-1] * self.size
        for k, (_, cells) in enumerate(self.cages):
            for c in cells:
                owner[c] = k
        return owner

    def __eq__(self, other):
        return (isinstance(other, Puzzle) and self.box == other.box
                and sorted(self.cages) == sorted(other.cages) and self.givens == other.givens)


def validate(puzzle):
    """Raise ValueError if the puzzle is not a well-formed Killer Sudoku."""
    n, size = puzzle.n, puzzle.size
    if puzzle.box < 2:
        raise ValueError("the box size must be at least 2")
    owner = [-1] * size
    for total, cells in puzzle.cages:
        if not cells:
            raise ValueError("empty cage")
        where = cell_name(cells[0], n)
        if len(cells) > n:
            raise ValueError("cage at %s has %d cells, but a cage can hold at most %d "
                             "(digits do not repeat in a cage)" % (where, len(cells), n))
        for c in cells:
            if not 0 <= c < size:
                raise ValueError("cell number %d outside the grid" % c)
            if owner[c] >= 0:
                raise ValueError("cell %s is in two cages" % cell_name(c, n))
            owner[c] = 1
        if not min_sum(len(cells)) <= total <= max_sum(len(cells), n):
            raise ValueError("cage at %s: %d different digits cannot add up to %d"
                             % (where, len(cells), total))
        if not is_connected(cells, n):
            raise ValueError("cage at %s is not connected" % where)
    missing = [c for c in range(size) if owner[c] < 0]
    if missing:
        raise ValueError("cell %s is not in any cage" % cell_name(missing[0], n))
    expected = n * n * (n + 1) // 2
    total = sum(t for t, _ in puzzle.cages)
    if total != expected:
        raise ValueError("the cage totals add up to %d, but the digits of a %dx%d grid add up "
                         "to %d" % (total, n, n, expected))
    for c, v in puzzle.givens.items():
        if not 0 <= c < size or not 1 <= v <= n:
            raise ValueError("invalid given %r=%r" % (c, v))


def parse_puzzle(text, name=""):
    section = None
    cage_rows, sums, given_rows = [], {}, []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key = line.rstrip(":").strip().lower()
        if key in ("cages", "sums", "givens"):
            section = key
            continue
        if section == "cages":
            cage_rows.append("".join(line.split()))
        elif section == "sums":
            line = line.replace(",", " ").replace(";", " ")
            if "=" in line or ":" in line:
                items = re.findall(r"(\S+?)\s*[=:]\s*(\d+)", line)
                rest = re.sub(r"(\S+?)\s*[=:]\s*(\d+)", "", line).strip()
                if not items or rest:
                    raise ValueError("line %d: expected 'symbol=total': %r" % (number, raw.strip()))
            else:
                words = line.split()
                if len(words) != 2 or not words[1].isdigit():
                    raise ValueError("line %d: expected '<symbol> <total>': %r"
                                     % (number, raw.strip()))
                items = [(words[0], words[1])]
            for symbol, total in items:
                if len(symbol) != 1:
                    raise ValueError("line %d: a cage symbol is one character: %r"
                                     % (number, symbol))
                if symbol in sums:
                    raise ValueError("line %d: second total for cage %r" % (number, symbol))
                sums[symbol] = int(total)
        elif section == "givens":
            given_rows.append("".join(line.split()))
        else:
            raise ValueError("line %d: expected the section 'cages' first" % number)
    n = len(cage_rows)
    box = int(round(n ** 0.5))
    if n < 4 or box * box != n:
        raise ValueError("the 'cages' section needs n lines with n = 4, 9, 16, ... (got %d)" % n)
    if any(len(row) != n for row in cage_rows):
        raise ValueError("every line of the 'cages' section needs %d symbols" % n)
    cells_of = {}
    for r, row in enumerate(cage_rows):
        for c, symbol in enumerate(row):
            cells_of.setdefault(symbol, []).append(r * n + c)
    for symbol in cells_of:
        if symbol not in sums:
            raise ValueError("no total for cage %r" % symbol)
    for symbol in sums:
        if symbol not in cells_of:
            raise ValueError("total for cage %r, which is not in the grid" % symbol)
    givens = {}
    if given_rows:
        if len(given_rows) != n or any(len(row) != n for row in given_rows):
            raise ValueError("the 'givens' section needs %d lines of %d characters" % (n, n))
        for r, row in enumerate(given_rows):
            for c, ch in enumerate(row):
                if ch in ".0":
                    continue
                if not ch.isdigit() or not 1 <= int(ch) <= n:
                    raise ValueError("invalid given %r in row %d" % (ch, r + 1))
                givens[r * n + c] = int(ch)
    order = sorted(cells_of, key=lambda s: min(cells_of[s]))
    puzzle = Puzzle(box, [(sums[s], cells_of[s]) for s in order], givens, name)
    validate(puzzle)
    return puzzle


def read_puzzle(path):
    with open(path) as handle:
        return parse_puzzle(handle.read(), name=path)


def format_puzzle(puzzle, comment=None):
    if len(puzzle.cages) > len(SYMBOLS):
        raise ValueError("more than %d cages" % len(SYMBOLS))
    n = puzzle.n
    owner = puzzle.cage_index()
    order = sorted(range(len(puzzle.cages)), key=lambda k: min(puzzle.cages[k][1]))
    symbol = dict((k, SYMBOLS[i]) for i, k in enumerate(order))
    lines = []
    if comment:
        lines.extend("# " + line for line in comment.splitlines())
    lines.append("cages")
    for r in range(n):
        lines.append("".join(symbol[owner[r * n + c]] for c in range(n)))
    lines.append("sums")
    lines.extend("%s %d" % (symbol[k], puzzle.cages[k][0]) for k in order)
    if puzzle.givens:
        lines.append("givens")
        for r in range(n):
            lines.append("".join(str(puzzle.givens.get(r * n + c, ".")) for c in range(n)))
    return "\n".join(lines) + "\n"


def check_solution(puzzle, grid):
    """Independent check of a filled grid against the rules; list of violations."""
    n, b = puzzle.n, puzzle.box
    if len(grid) != n * n or any(not isinstance(v, int) or not 1 <= v <= n for v in grid):
        return ["the grid must contain %d digits 1..%d" % (n * n, n)]
    digits = list(range(1, n + 1))
    problems = []
    for r in range(n):
        if sorted(grid[r * n:(r + 1) * n]) != digits:
            problems.append("row %d" % (r + 1))
    for c in range(n):
        if sorted(grid[c::n]) != digits:
            problems.append("column %d" % (c + 1))
    for br in range(b):
        for bc in range(b):
            values = [grid[(br * b + i) * n + bc * b + j] for i in range(b) for j in range(b)]
            if sorted(values) != digits:
                problems.append("box %d" % (br * b + bc + 1))
    for total, cells in puzzle.cages:
        values = [grid[c] for c in cells]
        if len(set(values)) != len(values):
            problems.append("cage at %s repeats a digit" % cell_name(cells[0], n))
        if sum(values) != total:
            problems.append("cage at %s adds up to %d instead of %d"
                            % (cell_name(cells[0], n), sum(values), total))
    for c, v in puzzle.givens.items():
        if grid[c] != v:
            problems.append("given digit at %s changed" % cell_name(c, n))
    return problems


# --------------------------------------------------------------------- model

class Model(object):
    """Constraint network of a puzzle and the propagators used by MAC.

    Domains are bit masks: bit v-1 is set when digit v is still possible."""

    def __init__(self, puzzle, implied=False, alldiff="global"):
        if alldiff not in ("binary", "global"):
            raise ValueError("unknown AllDifferent propagation %r" % alldiff)
        n, b, size = puzzle.n, puzzle.box, puzzle.size
        self.puzzle = puzzle
        self.global_alldiff = alldiff == "global"
        self.n, self.size = n, size
        self.full = (1 << n) - 1
        rows = [tuple(r * n + c for c in range(n)) for r in range(n)]
        cols = [tuple(r * n + c for r in range(n)) for c in range(n)]
        boxes = [tuple((br * b + i) * n + bc * b + j for i in range(b) for j in range(b))
                 for br in range(b) for bc in range(b)]
        self.units = rows + cols + boxes
        self.units_of = [[] for _ in range(size)]
        for u, cells in enumerate(self.units):
            for c in cells:
                self.units_of[c].append(u)
        self.cage_of = puzzle.cage_index()
        self.sums = list(puzzle.cages)        # sum + all-different constraints (cages first)
        self.implied = []
        if implied:
            known = set(frozenset(cells) for _, cells in self.sums)
            for u, cells in enumerate(self.units):
                unit = set(cells)
                inside, total = set(), n * (n + 1) // 2
                for k in sorted(set(self.cage_of[c] for c in cells if self.cage_of[c] >= 0)):
                    cage_total, cage_cells = puzzle.cages[k]
                    if unit.issuperset(cage_cells):
                        inside.update(cage_cells)
                        total -= cage_total
                rest = tuple(c for c in cells if c not in inside)
                if 0 < len(rest) < n and frozenset(rest) not in known:
                    known.add(frozenset(rest))
                    self.sums.append((total, rest))
                    self.implied.append((u, total, rest))
        self.sums_of = [[] for _ in range(size)]
        for k, (_, cells) in enumerate(self.sums):
            for c in cells:
                self.sums_of[c].append(k)
        peers = [set() for _ in range(size)]
        for cells in self.units + [cells for _, cells in puzzle.cages]:
            for c in cells:
                peers[c].update(cells)
        for c in range(size):
            peers[c].discard(c)
        self.peers = [tuple(sorted(p)) for p in peers]
        masks = range(1 << n)
        self.POP = [bin(m).count("1") for m in masks]
        self.SUMS = [sum(d + 1 for d in range(n) if m >> d & 1) for m in masks]
        self.DIGITS = [[d + 1 for d in range(n) if m >> d & 1] for m in masks]
        self.BITS = [[d for d in range(n) if m >> d & 1] for m in masks]
        self.minsum = [min_sum(j) for j in range(n + 1)]
        self.maxsum = [max_sum(j, n) for j in range(n + 1)]
        self.cache = {}       # (total, domains of the cells) -> supported values or False
        self.unit_cache = {}  # domains of the cells of a unit -> supported values or False

    def bit(self, v):
        return 1 << (v - 1) if 1 <= v <= self.n else 0

    def initial_domains(self):
        dom = [self.full] * self.size
        for c, v in self.puzzle.givens.items():
            dom[c] = 1 << (v - 1)
        return dom

    def propagate(self, dom, changed=(), everything=False, counter=None):
        """Propagate to a fixpoint (in place).  False if a domain becomes empty.

        * singleton elimination = arc consistency of the binary != constraints
          (rows, columns, boxes, cages);
        * GAC of every sum constraint (cages and implied constraints);
        * with alldiff="global": GAC of AllDifferent for every row, column and box.
        counter, if given, counts the removed values per propagator."""
        peers, sums_of, units_of = self.peers, self.sums_of, self.units_of
        global_alldiff = self.global_alldiff
        pending = [False] * self.size
        stack = []
        dirty_sums, dirty_units = set(), set()
        if everything:
            dirty_sums.update(range(len(self.sums)))
            if global_alldiff:
                dirty_units.update(range(len(self.units)))
            changed = range(self.size)
        for c in changed:
            if not pending[c]:
                pending[c] = True
                stack.append(c)
        while True:
            while stack:
                c = stack.pop()
                pending[c] = False
                d = dom[c]
                dirty_sums.update(sums_of[c])
                if global_alldiff:
                    dirty_units.update(units_of[c])
                if d & (d - 1) == 0:                       # singleton
                    keep = ~d
                    for p in peers[c]:
                        dp = dom[p]
                        if dp & d:
                            dp &= keep
                            if not dp:
                                return False
                            dom[p] = dp
                            if counter is not None:
                                counter["peers"] += 1
                            if not pending[p]:
                                pending[p] = True
                                stack.append(p)
            if dirty_sums:
                result = self.revise_sum(dom, dirty_sums.pop(), counter)
            elif dirty_units:
                result = self.revise_alldiff(dom, dirty_units.pop(), counter)
            else:
                return True
            if result is None:
                return False
            for c in result:
                if not pending[c]:
                    pending[c] = True
                    stack.append(c)

    def revise_sum(self, dom, k, counter=None):
        """GAC of constraint k (sum = total, all cells different).  Returns the
        cells whose domains shrank, or None if the constraint cannot be met.

        Dynamic program over the cells c_1..c_m of the constraint: a state after
        i cells is the set (bit mask) of digits used by c_1..c_i.  Forward pass:
        states reachable from the empty set; backward pass: states from which a
        full set with the right total is reachable.  Digit v of cell c_i is
        supported iff some reachable state M before c_i, v not in M, leads to a
        good state M + {v}.  At most 2^n states, so the work does not grow with
        the number of solutions of the cage."""
        total, cells = self.sums[k]
        m = len(cells)
        if m == 1:
            c = cells[0]
            new = dom[c] & self.bit(total)
            if not new:
                return None
            if new == dom[c]:
                return ()
            if counter is not None:
                counter["sums"] += self.POP[dom[c]] - 1
            dom[c] = new
            return (c,)
        doms = [dom[c] for c in cells]
        key = (total,) + tuple(doms)
        new = self.cache.get(key)
        if new is None:
            new = self._gac_sum(total, doms)
            if len(self.cache) > 300000:
                self.cache.clear()
            self.cache[key] = new
        if new is False:
            return None
        changed = []
        for i in range(m):
            if new[i] != doms[i]:
                if counter is not None:
                    counter["sums"] += self.POP[doms[i]] - self.POP[new[i]]
                dom[cells[i]] = new[i]
                changed.append(cells[i])
        return changed

    def _gac_sum(self, total, doms):
        """Supported values of every cell (tuple of masks), or False (see revise_sum)."""
        m = len(doms)
        SUMS, maxsum, minsum = self.SUMS, self.maxsum, self.minsum
        layers = [(0,)]
        layer = (0,)
        for i in range(m):
            d = doms[i]
            rest = m - i - 1
            lo, hi = total - maxsum[rest], total - minsum[rest]
            nxt = set()
            for mask in layer:
                avail = d & ~mask
                while avail:
                    low = avail & -avail
                    avail ^= low
                    if lo <= SUMS[mask | low] <= hi:
                        nxt.add(mask | low)
            if not nxt:
                return False
            layers.append(nxt)
            layer = nxt
        good = layer                    # last layer: lo == hi == total
        new = [0] * m
        for i in range(m - 1, -1, -1):
            d = doms[i]
            previous, support = set(), 0
            for mask in layers[i]:
                avail = d & ~mask
                while avail:
                    low = avail & -avail
                    avail ^= low
                    if (mask | low) in good:
                        previous.add(mask)
                        support |= low
            if not support:
                return False
            new[i] = support
            good = previous
        return tuple(new)

    def revise_alldiff(self, dom, u, counter=None):
        """GAC of AllDifferent on unit u (a row, column or box).  Returns the
        cells whose domains shrank, or None if the constraint cannot be met."""
        cells = self.units[u]
        doms = tuple(dom[c] for c in cells)
        new = self.unit_cache.get(doms)
        if new is None:
            new = self._gac_alldiff(doms)
            if len(self.unit_cache) > 300000:
                self.unit_cache.clear()
            self.unit_cache[doms] = new
        if new is False:
            return None
        changed = []
        for i, c in enumerate(cells):
            if new[i] != doms[i]:
                if counter is not None:
                    counter["alldiff"] += self.POP[doms[i]] - self.POP[new[i]]
                dom[c] = new[i]
                changed.append(c)
        return changed

    def _gac_alldiff(self, doms):
        """Regin (1994): a value v of cell i is supported iff the edge (i, v) is in
        some maximum matching of the bipartite cell-value graph.  A unit has as
        many cells as digits, so the matching must be perfect, and an edge that
        is not in the found matching M is supported iff it lies on an alternating
        cycle, i.e. iff its two ends are in the same strongly connected component
        of the graph with edges cell -> value for M and value -> cell otherwise."""
        m, n = len(doms), self.n
        BITS = self.BITS
        values = [BITS[d] for d in doms]
        match_cell = [-1] * m
        match_val = [-1] * n

        def augment(i, seen):
            for v in values[i]:
                if not seen[v]:
                    seen[v] = True
                    if match_val[v] < 0 or augment(match_val[v], seen):
                        match_val[v] = i
                        match_cell[i] = v
                        return True
            return False

        for i in range(m):
            for v in values[i]:             # greedy start, then augmenting paths
                if match_val[v] < 0:
                    match_val[v] = i
                    match_cell[i] = v
                    break
        for i in range(m):
            if match_cell[i] < 0 and not augment(i, [False] * n):
                return False
        # nodes 0..m-1 = cells, m..m+n-1 = digits
        adj = [[] for _ in range(m + n)]
        for i in range(m):
            for v in values[i]:
                if match_cell[i] == v:
                    adj[i].append(m + v)
                else:
                    adj[m + v].append(i)
        comp = _strongly_connected_components(adj)
        new = list(doms)
        for i in range(m):
            for v in values[i]:
                if match_cell[i] != v and comp[i] != comp[m + v]:
                    new[i] &= ~(1 << v)
        return tuple(new)


def _strongly_connected_components(adj):
    """Component number of every node (Tarjan's algorithm, iterative)."""
    size = len(adj)
    index = [-1] * size
    low = [0] * size
    comp = [-1] * size
    on_stack = [False] * size
    stack, counter, components = [], 0, 0
    for root in range(size):
        if index[root] >= 0:
            continue
        work = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            node, k = work[-1]
            if k < len(adj[node]):
                work[-1] = (node, k + 1)
                nxt = adj[node][k]
                if index[nxt] < 0:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack[nxt] = True
                    work.append((nxt, 0))
                elif on_stack[nxt] and index[nxt] < low[node]:
                    low[node] = index[nxt]
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    if low[node] < low[parent]:
                        low[parent] = low[node]
                if low[node] == index[node]:
                    while True:
                        x = stack.pop()
                        on_stack[x] = False
                        comp[x] = components
                        if x == node:
                            break
                    components += 1
    return comp


def root_propagation(puzzle, implied=False, alldiff="global"):
    """Propagation before any search (MAC at the root): (domains or None, counter, model)."""
    model = Model(puzzle, implied, alldiff)
    dom = model.initial_domains()
    counter = {"peers": 0, "sums": 0, "alldiff": 0}
    ok = model.propagate(dom, everything=True, counter=counter)
    return (dom if ok else None), counter, model


# -------------------------------------------------------------------- search

class SearchLimit(Exception):
    pass


SearchResult = namedtuple("SearchResult", "status solutions nodes fails seconds exhausted "
                                          "root_values root_fixed")

CONFIGS = (  # name, algorithm, AllDifferent, variable order, value order, implied
    ("BT", "bt", "binary", "static", "asc", False),
    ("FC", "fc", "binary", "static", "asc", False),
    ("FC+MRV", "fc", "binary", "mrv", "asc", False),
    ("FC+MRVr", "fc", "binary", "mrv_row", "asc", False),
    ("MAC", "mac", "binary", "static", "asc", False),
    ("MAC+MRV", "mac", "binary", "mrv", "asc", False),
    ("MACg+MRV", "mac", "global", "mrv", "asc", False),
    ("MACg+MRV+LCV", "mac", "global", "mrv", "lcv", False),
    ("MACg+MRV+45", "mac", "global", "mrv", "asc", True),
)
BEST = "MACg+MRV+45"


class Solver(object):
    """Backtracking search: bt (checks only), fc (forward checking) or mac.

    nodes = number of assignments tried during the search: bt counts only the
    assignments that pass the consistency check, fc and mac every value tried
    (fc also branches on cells with a single value left, mac does not);
    fails = assignments rejected by forward checking / propagation (fc, mac)."""

    def __init__(self, puzzle, algorithm="mac", var_order="mrv", value_order="asc",
                 implied=False, rng=None, alldiff="global"):
        if algorithm not in ("bt", "fc", "mac"):
            raise ValueError("unknown algorithm %r" % algorithm)
        if var_order not in ("static", "mrv", "mrv_row") or \
                value_order not in ("asc", "lcv", "random"):
            raise ValueError("unknown variable or value order")
        if algorithm == "bt" and (var_order, value_order) != ("static", "asc"):
            raise ValueError("bt uses the static variable order and increasing values")
        if implied and algorithm != "mac":
            raise ValueError("implied constraints are used only by mac")
        if alldiff == "global" and algorithm != "mac":
            alldiff = "binary"          # bt and fc check the != constraints directly
        self.puzzle = puzzle
        self.algorithm, self.var_order, self.value_order = algorithm, var_order, value_order
        self.rng = rng or random.Random(1)
        self.model = Model(puzzle, implied, alldiff)

    # ------------------------------------------------------------ driver

    def solve(self, max_solutions=1, time_limit=None, node_limit=None):
        """Search for up to max_solutions solutions.  status: "solved",
        "no_solution" or "limit"; exhausted = the whole search space was explored."""
        self.max_solutions = max_solutions
        self.solutions = []
        self.nodes = self.fails = 0
        self.node_limit = node_limit
        t0 = time.time()
        self.deadline = None if time_limit is None else t0 + time_limit
        root_values = root_fixed = None
        stopped = limit = False
        try:
            if self.algorithm == "mac":
                dom = self.model.initial_domains()
                if self.model.propagate(dom, everything=True):
                    POP = self.model.POP
                    root_values = sum(POP[d] for d in dom)
                    root_fixed = sum(1 for d in dom if POP[d] == 1)
                    stopped = self._mac(dom)
                else:
                    root_values = root_fixed = 0
            elif self.algorithm == "fc":
                start = self._fc_start()
                if start is not None:
                    root_values = sum(self.model.POP[d] for d in start[1])
                    stopped = self._fc(*start)
            else:
                if self._bt_start():
                    stopped = self._bt(0)
        except SearchLimit:
            limit = True
        seconds = time.time() - t0
        status = "limit" if limit else ("solved" if self.solutions else "no_solution")
        return SearchResult(status, self.solutions, self.nodes, self.fails, seconds,
                            not (limit or stopped), root_values, root_fixed)

    def _tick(self):
        self.nodes += 1
        if self.node_limit is not None and self.nodes > self.node_limit:
            raise SearchLimit()
        if self.deadline is not None and (self.nodes & 255) == 0 and \
                time.time() > self.deadline:
            raise SearchLimit()

    def _found(self, grid):
        self.solutions.append(grid)
        return len(self.solutions) >= self.max_solutions

    def _order_values(self, digits, dom, x, is_free):
        if self.value_order == "asc":
            return digits
        if self.value_order == "random":
            digits = list(digits)
            self.rng.shuffle(digits)
            return digits
        peers = self.model.peers[x]          # LCV: fewest values removed from free peers

        def removed(v):
            bit = 1 << (v - 1)
            return sum(1 for p in peers if is_free(p) and dom[p] & bit)

        return sorted(digits, key=lambda v: (removed(v), v))

    # --------------------------------------------------------------- MAC

    def _select_mac(self, dom):
        POP = self.model.POP
        size = self.model.size
        if self.var_order == "static":
            for c in range(size):
                if POP[dom[c]] > 1:
                    return c
            return -1
        if self.var_order == "mrv_row":
            best, best_size = -1, 99
            for c in range(size):
                k = POP[dom[c]]
                if 1 < k < best_size:
                    best, best_size = c, k
            return best
        best_size, ties = 99, []
        for c in range(size):
            k = POP[dom[c]]
            if k > 1:
                if k < best_size:
                    best_size, ties = k, [c]
                elif k == best_size:
                    ties.append(c)
        if not ties:
            return -1
        if len(ties) == 1:
            return ties[0]
        peers = self.model.peers                  # degree heuristic
        return max(ties, key=lambda c: (sum(1 for p in peers[c] if POP[dom[p]] > 1), -c))

    def _mac(self, dom):
        x = self._select_mac(dom)
        if x < 0:
            return self._found([self.model.DIGITS[d][0] for d in dom])
        POP = self.model.POP
        values = self._order_values(self.model.DIGITS[dom[x]], dom, x,
                                    lambda p: POP[dom[p]] > 1)
        for v in values:
            self._tick()
            child = dom[:]
            child[x] = 1 << (v - 1)
            if self.model.propagate(child, (x,)):
                if self._mac(child):
                    return True
            else:
                self.fails += 1
        return False

    # ---------------------------------------------------------------- FC

    def _fc_start(self):
        model = self.model
        assign = [0] * model.size
        dom = [model.full] * model.size
        for total, cells in model.puzzle.cages:          # node consistency
            if len(cells) == 1:
                dom[cells[0]] &= model.bit(total)
                if not dom[cells[0]]:
                    return None
        for c, v in sorted(model.puzzle.givens.items()):
            if not dom[c] & (1 << (v - 1)):
                return None
            assign[c] = v
            dom[c] = 1 << (v - 1)
            if not self._forward_check(assign, dom, c, v):
                return None
        return assign, dom

    def _forward_check(self, assign, dom, x, v):
        """Remove from the free cells the values that conflict with X = v."""
        model = self.model
        bit = 1 << (v - 1)
        keep = ~bit
        for p in model.peers[x]:
            if not assign[p]:
                d = dom[p]
                if d & bit:
                    d &= keep
                    if not d:
                        return False
                    dom[p] = d
        k = model.cage_of[x]
        if k < 0:
            return True
        total, cells = model.puzzle.cages[k]
        s, free = 0, []
        for c in cells:
            if assign[c]:
                s += assign[c]
            else:
                free.append(c)
        r = len(free)
        if r == 0:
            return s == total
        if r == 1:
            allowed = model.bit(total - s)
        else:                       # a free cell plus r-1 other distinct digits
            lo = max(1, total - s - model.maxsum[r - 1])
            hi = min(model.n, total - s - model.minsum[r - 1])
            allowed = ((1 << hi) - 1) & ~((1 << (lo - 1)) - 1) if lo <= hi else 0
        for c in free:
            dom[c] &= allowed
            if not dom[c]:
                return False
        return True

    def _select_fc(self, assign, dom):
        size = self.model.size
        if self.var_order == "static":
            for c in range(size):
                if not assign[c]:
                    return c
            return -1
        POP = self.model.POP
        if self.var_order == "mrv_row":
            best, best_size = -1, 99
            for c in range(size):
                if not assign[c] and POP[dom[c]] < best_size:
                    best, best_size = c, POP[dom[c]]
            return best
        best_size, ties = 99, []
        for c in range(size):
            if not assign[c]:
                k = POP[dom[c]]
                if k < best_size:
                    best_size, ties = k, [c]
                elif k == best_size:
                    ties.append(c)
        if not ties:
            return -1
        if len(ties) == 1:
            return ties[0]
        peers = self.model.peers
        return max(ties, key=lambda c: (sum(1 for p in peers[c] if not assign[p]), -c))

    def _fc(self, assign, dom):
        x = self._select_fc(assign, dom)
        if x < 0:
            return self._found(list(assign))
        values = self._order_values(self.model.DIGITS[dom[x]], dom, x, lambda p: not assign[p])
        for v in values:
            self._tick()
            child_assign = assign[:]
            child_dom = dom[:]
            child_assign[x] = v
            child_dom[x] = 1 << (v - 1)
            if self._forward_check(child_assign, child_dom, x, v):
                if self._fc(child_assign, child_dom):
                    return True
            else:
                self.fails += 1
        return False

    # ---------------------------------------------------------------- BT

    def _bt_start(self):
        model = self.model
        self.assign = [0] * model.size
        self.cage_sum = [0] * len(model.puzzle.cages)
        self.cage_count = [0] * len(model.puzzle.cages)
        for c, v in sorted(model.puzzle.givens.items()):
            if not self._consistent(c, v):
                return False
            self._place(c, v)
        self.order = [c for c in range(model.size) if c not in model.puzzle.givens]
        return True

    def _consistent(self, x, v):
        """Check X = v against the assigned cells (no look-ahead)."""
        assign = self.assign
        for p in self.model.peers[x]:
            if assign[p] == v:
                return False
        k = self.model.cage_of[x]
        total, cells = self.model.puzzle.cages[k]
        s = self.cage_sum[k] + v
        if s > total:
            return False
        if self.cage_count[k] + 1 == len(cells) and s != total:
            return False
        return True

    def _place(self, x, v):
        k = self.model.cage_of[x]
        self.assign[x] = v
        self.cage_sum[k] += v
        self.cage_count[k] += 1

    def _remove(self, x):
        k = self.model.cage_of[x]
        self.cage_sum[k] -= self.assign[x]
        self.cage_count[k] -= 1
        self.assign[x] = 0

    def _bt(self, i):
        if i == len(self.order):
            return self._found(list(self.assign))
        x = self.order[i]
        for v in range(1, self.model.n + 1):
            if self._consistent(x, v):
                self._tick()
                self._place(x, v)
                if self._bt(i + 1):
                    return True
                self._remove(x)
        return False


def make_solver(puzzle, config=BEST):
    """Solver for one of the named configurations of CONFIGS."""
    for name, algorithm, alldiff, order, values, implied in CONFIGS:
        if name == config:
            return Solver(puzzle, algorithm, order, values, implied, alldiff=alldiff)
    raise ValueError("unknown configuration %r" % config)


def solve(puzzle, config=BEST, max_solutions=1, time_limit=None, node_limit=None):
    """Solve with one of the named configurations of CONFIGS."""
    return make_solver(puzzle, config).solve(max_solutions, time_limit, node_limit)


def count_solutions(puzzle, limit=2, time_limit=None, node_limit=50000):
    """Number of solutions up to `limit` (None if the node or time limit was reached).
    The default node limit keeps the generator deterministic (independent of the
    speed of the computer)."""
    result = solve(puzzle, BEST, limit, time_limit, node_limit)
    return None if result.status == "limit" else len(result.solutions)


# ------------------------------------------------------------ min-conflicts

MinConflictsResult = namedtuple("MinConflictsResult",
                                "solved grid steps restarts best_cost seconds best_grid")


def min_conflicts(puzzle, time_limit=10.0, restart_after=2000, max_steps=None, seed=1):
    """Min-conflicts local search (AIMA fig. 6.8) with random restarts.

    Complete assignments in which every row is a permutation of 1..n (so the
    row constraints always hold); a move swaps two free cells of a row.
    cost = number of pairs of equal digits in a column, box or cage
         + sum over the cages of |cage sum - total|.
    Each step picks a random cell in conflict and makes the swap within its row
    that gives the lowest cost (staying is allowed; ties are broken randomly)."""
    rng = random.Random(seed)
    n, b, size = puzzle.n, puzzle.box, puzzle.size
    col = [c % n for c in range(size)]
    box = [(c // n) // b * b + (c % n) // b for c in range(size)]
    cage = puzzle.cage_index()
    totals = [t for t, _ in puzzle.cages]
    fixed = puzzle.givens
    rows_free = [[r * n + c for c in range(n) if r * n + c not in fixed] for r in range(n)]
    free = [c for row in rows_free for c in row]
    t0 = time.time()
    state = {}

    def start():
        grid = [0] * size
        for r in range(n):
            used = set(v for c, v in fixed.items() if c // n == r)
            digits = [v for v in range(1, n + 1) if v not in used]
            rng.shuffle(digits)
            for c, v in zip(rows_free[r], digits):
                grid[c] = v
        for c, v in fixed.items():
            grid[c] = v
        colc = [[0] * (n + 1) for _ in range(n)]
        boxc = [[0] * (n + 1) for _ in range(n)]
        cagec = [[0] * (n + 1) for _ in totals]
        csum = [0] * len(totals)
        for c in range(size):
            v = grid[c]
            colc[col[c]][v] += 1
            boxc[box[c]][v] += 1
            cagec[cage[c]][v] += 1
            csum[cage[c]] += v
        cost = sum(k * (k - 1) // 2 for group in colc + boxc + cagec for k in group)
        cost += sum(abs(s - t) for s, t in zip(csum, totals))
        state.update(grid=grid, colc=colc, boxc=boxc, cagec=cagec, csum=csum, cost=cost)

    def delta(a, x):
        grid, colc, boxc, cagec, csum = (state["grid"], state["colc"], state["boxc"],
                                         state["cagec"], state["csum"])
        va, vx = grid[a], grid[x]
        ca, cx = col[a], col[x]
        d = colc[ca][vx] - colc[ca][va] + 1 + colc[cx][va] - colc[cx][vx] + 1
        ba, bx = box[a], box[x]
        if ba != bx:
            d += boxc[ba][vx] - boxc[ba][va] + 1 + boxc[bx][va] - boxc[bx][vx] + 1
        ka, kx = cage[a], cage[x]
        if ka != kx:
            d += cagec[ka][vx] - cagec[ka][va] + 1 + cagec[kx][va] - cagec[kx][vx] + 1
            sa, sx = csum[ka], csum[kx]
            d += abs(sa - va + vx - totals[ka]) - abs(sa - totals[ka])
            d += abs(sx - vx + va - totals[kx]) - abs(sx - totals[kx])
        return d

    def swap(a, x):
        grid, colc, boxc, cagec, csum = (state["grid"], state["colc"], state["boxc"],
                                         state["cagec"], state["csum"])
        va, vx = grid[a], grid[x]
        for cell, old, new in ((a, va, vx), (x, vx, va)):
            colc[col[cell]][old] -= 1
            colc[col[cell]][new] += 1
            boxc[box[cell]][old] -= 1
            boxc[box[cell]][new] += 1
            cagec[cage[cell]][old] -= 1
            cagec[cage[cell]][new] += 1
            csum[cage[cell]] += new - old
            grid[cell] = new

    start()
    best = state["cost"]
    best_grid = list(state["grid"])
    steps = restarts = 0
    while state["cost"] > 0:
        if max_steps is not None and steps >= max_steps:
            break
        if steps % 128 == 0 and time.time() - t0 > time_limit:
            break
        if steps and steps % restart_after == 0:
            restarts += 1
            start()
            if state["cost"] < best:
                best, best_grid = state["cost"], list(state["grid"])
        grid, colc, boxc, cagec, csum = (state["grid"], state["colc"], state["boxc"],
                                         state["cagec"], state["csum"])
        conflicted = [c for c in free
                      if colc[col[c]][grid[c]] > 1 or boxc[box[c]][grid[c]] > 1
                      or cagec[cage[c]][grid[c]] > 1 or csum[cage[c]] != totals[cage[c]]]
        if not conflicted:
            break                       # only given digits conflict: no solution
        a = rng.choice(conflicted)
        best_delta, choices = 0, [None]
        for x in rows_free[a // n]:
            if x != a:
                d = delta(a, x)
                if d < best_delta:
                    best_delta, choices = d, [x]
                elif d == best_delta:
                    choices.append(x)
        pick = rng.choice(choices)
        if pick is not None:
            swap(a, pick)
            state["cost"] += best_delta
            if state["cost"] < best:
                best, best_grid = state["cost"], list(state["grid"])
        steps += 1
    solved = state["cost"] == 0
    return MinConflictsResult(solved, list(state["grid"]) if solved else None, steps, restarts,
                              best, time.time() - t0, best_grid)


# ---------------------------------------------------------------- generator

def random_grid(box, rng):
    """A random complete Sudoku grid (MAC with MRV and random value order)."""
    solver = Solver(Puzzle(box, []), "mac", "mrv", "random", rng=rng, alldiff="global")
    return solver.solve().solutions[0]


def random_cages(grid, box, sizes, rng, max_size=None):
    """Random partition of the grid into connected cages without repeated digits.
    Cage sizes are drawn from `sizes`; if 1 is not in `sizes`, left-over one-cell
    cages are merged into a neighbouring cage when possible."""
    n = box * box
    max_size = max_size or max(sizes)
    owner = [-1] * (n * n)
    groups = []
    order = list(range(n * n))
    rng.shuffle(order)
    for start in order:
        if owner[start] >= 0:
            continue
        target = rng.choice(sizes)
        k = len(groups)
        cells, digits = [start], {grid[start]}
        owner[start] = k
        while len(cells) < target:
            frontier = sorted(set(d for c in cells for d in neighbours(c, n)
                                  if owner[d] < 0 and grid[d] not in digits))
            if not frontier:
                break
            d = rng.choice(frontier)
            owner[d] = k
            cells.append(d)
            digits.add(grid[d])
        groups.append(cells)
    if 1 not in sizes:
        for k in range(len(groups)):
            if len(groups[k]) != 1:
                continue
            c = groups[k][0]
            options = sorted(set(owner[d] for d in neighbours(c, n)) - {k})
            options = [j for j in options if len(groups[j]) < max_size
                       and grid[c] not in set(grid[x] for x in groups[j])]
            if options:
                j = rng.choice(options)
                groups[j].append(c)
                owner[c] = j
                groups[k] = []
    return [(sum(grid[c] for c in cells), cells) for cells in groups if cells]


def generate_puzzle(box, sizes, rng, max_tries=2000, max_size=None, name=""):
    """Random Killer Sudoku with a unique solution: (puzzle, solution, tries)."""
    grid = random_grid(box, rng)
    for tries in range(1, max_tries + 1):
        if tries % 50 == 0:
            grid = random_grid(box, rng)
        puzzle = Puzzle(box, random_cages(grid, box, sizes, rng, max_size), name=name)
        if count_solutions(puzzle) == 1:
            return puzzle, grid, tries
    raise RuntimeError("no puzzle with a unique solution after %d tries" % max_tries)


def merge_cages(puzzle, solution, rng, target, max_size=6, max_failures=60, node_limit=20000):
    """Make a puzzle harder: merge two neighbouring cages (their digits must differ
    in the solution) as long as the solution stays unique, until the puzzle has
    `target` cages or `max_failures` merges in a row were rejected.
    Returns (puzzle, accepted merges, rejected merges)."""
    n = puzzle.n
    cages = [(t, list(cells)) for t, cells in puzzle.cages]
    accepted = rejected = failures = 0
    while len(cages) > target and failures < max_failures:
        owner = {}
        for k, (_, cells) in enumerate(cages):
            for c in cells:
                owner[c] = k
        pairs = set()
        for k, (_, cells) in enumerate(cages):
            for c in cells:
                for d in neighbours(c, n):
                    j = owner[d]
                    if j > k:
                        pairs.add((k, j))
        candidates = [(k, j) for k, j in sorted(pairs)
                      if len(cages[k][1]) + len(cages[j][1]) <= max_size
                      and not set(solution[c] for c in cages[k][1])
                      & set(solution[c] for c in cages[j][1])]
        if not candidates:
            break
        k, j = rng.choice(candidates)
        merged = (cages[k][0] + cages[j][0], cages[k][1] + cages[j][1])
        trial = [cage for i, cage in enumerate(cages) if i not in (k, j)] + [merged]
        if count_solutions(Puzzle(puzzle.box, trial), node_limit=node_limit) == 1:
            cages = trial
            accepted += 1
            failures = 0
        else:
            rejected += 1
            failures += 1
    return Puzzle(puzzle.box, cages, puzzle.givens, puzzle.name), accepted, rejected


# ---------------------------------------------------------------------- CLI

def grid_lines(values, box):
    """Rows of a grid with box separators; values are digits, symbols or '.'."""
    n = box * box
    lines = []
    for r in range(n):
        if r and r % box == 0:
            lines.append("-+-".join(["-" * (2 * box - 1)] * box))
        row = [str(values[r * n + c]) for c in range(n)]
        lines.append(" | ".join(" ".join(row[i * box:(i + 1) * box]) for i in range(box)))
    return lines


def puzzle_summary(puzzle):
    sizes = [len(cells) for _, cells in puzzle.cages]
    return ("%dx%d, %d cages (sizes %d-%d, mean %.2f), %d given digits"
            % (puzzle.n, puzzle.n, len(sizes), min(sizes), max(sizes),
               float(sum(sizes)) / len(sizes), len(puzzle.givens)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Solve a Killer Sudoku as a constraint satisfaction problem.")
    parser.add_argument("puzzle", help="puzzle file (see the module documentation)")
    parser.add_argument("-a", "--algorithm", default="mac", choices=("bt", "fc", "mac"),
                        help="bt = backtracking, fc = forward checking, "
                             "mac = maintaining (generalized) arc consistency (default)")
    parser.add_argument("--alldiff", default="global", choices=("binary", "global"),
                        help="mac: propagation of the rows, columns and boxes: binary != "
                             "constraints or global AllDifferent (default)")
    parser.add_argument("--order", default="mrv", choices=("static", "mrv", "mrv_row"),
                        help="variable order: static, mrv (ties: degree heuristic, default) "
                             "or mrv_row (ties: row order)")
    parser.add_argument("--values", default="asc", choices=("asc", "lcv"),
                        help="value order (default increasing)")
    parser.add_argument("--implied", action="store_true",
                        help="add the implied 'rule of 45' constraints (mac only)")
    parser.add_argument("--count", type=int, default=1,
                        help="stop after this many solutions (2 checks uniqueness)")
    parser.add_argument("--time-limit", type=float, default=300.0,
                        help="time limit in seconds (default 300)")
    parser.add_argument("--compare", action="store_true",
                        help="run all solver configurations and compare them")
    parser.add_argument("--min-conflicts", action="store_true",
                        help="also run min-conflicts local search")
    args = parser.parse_args(argv)
    try:
        puzzle = read_puzzle(args.puzzle)
        if args.algorithm == "bt":
            args.order = "static"
        solver = Solver(puzzle, args.algorithm, args.order, args.values, args.implied,
                        alldiff=args.alldiff)
    except (OSError, ValueError) as err:
        print("error: %s" % err, file=sys.stderr)
        return 2

    n = puzzle.n
    print("Puzzle: %s  (%s)" % (args.puzzle, puzzle_summary(puzzle)))
    owner = puzzle.cage_index()
    order = sorted(range(len(puzzle.cages)), key=lambda k: min(puzzle.cages[k][1]))
    symbol = dict((k, SYMBOLS[i]) for i, k in enumerate(order))
    for line in grid_lines([symbol[owner[c]] for c in range(puzzle.size)], puzzle.box):
        print("  " + line)
    print("  " + "  ".join("%s=%d" % (symbol[k], puzzle.cages[k][0]) for k in order))
    dom, counter, model = root_propagation(puzzle, args.implied, args.alldiff)
    if dom is None:
        print("Propagation before search: contradiction - the puzzle has no solution.")
    else:
        POP = model.POP
        print("Propagation before search (%s AllDifferent%s): %d of %d values remain, "
              "%d cells fixed"
              % (args.alldiff,
                 ", %d implied constraints" % len(model.implied) if args.implied else "",
                 sum(POP[d] for d in dom), n * n * n, sum(1 for d in dom if POP[d] == 1)))
        print("  removed values: %d by cage sums, %d by != , %d by AllDifferent"
              % (counter["sums"], counter["peers"], counter["alldiff"]))
    print()

    if args.compare:
        print("%-13s %-10s %10s %8s %9s" % ("solver", "status", "nodes", "fails", "seconds"))
        solution = None
        for config in CONFIGS:
            result = make_solver(puzzle, config[0]).solve(args.count, args.time_limit)
            print("%-13s %-10s %10d %8d %9.3f" % (config[0], result.status, result.nodes,
                                                  result.fails, result.seconds))
            if result.solutions and solution is None:
                solution = result.solutions[0]
        result = None
    else:
        result = solver.solve(args.count, args.time_limit)
        print("Solver %s (%s%s order, %s values%s): %s, %d nodes, %d fails, %.3f s"
              % (args.algorithm, "%s AllDifferent, " % args.alldiff
                 if args.algorithm == "mac" else "", args.order, args.values,
                 ", implied constraints" if args.implied else "", result.status,
                 result.nodes, result.fails, result.seconds))
        if args.count > 1 and result.status != "limit":
            print("Solutions found: %d%s" % (len(result.solutions),
                                             " (search complete)" if result.exhausted else ""))
        solution = result.solutions[0] if result.solutions else None
    if args.min_conflicts:
        mc = min_conflicts(puzzle, time_limit=min(args.time_limit, 30.0))
        print("Min-conflicts: %s after %d steps (%d restarts, best cost %d, %.2f s)"
              % ("solved" if mc.solved else "not solved", mc.steps, mc.restarts, mc.best_cost,
                 mc.seconds))
    if solution is None:
        print("\nNo solution found.")
        return 1
    problems = check_solution(puzzle, solution)
    print("Check: %s" % ("all rules satisfied" if not problems else "; ".join(problems)))
    print()
    for line in grid_lines(solution, puzzle.box):
        print("  " + line)
    return 0 if not problems else 4


if __name__ == "__main__":
    sys.exit(main())
