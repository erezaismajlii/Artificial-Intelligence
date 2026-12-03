#!/usr/bin/env python3
# =============================================================================
# Task 2 - Seating 100 guests at 10 tables as SAT
# Model:       propositional formula in CNF, solved with a CDCL SAT solver
# Variables:   x[i,t] = "guest i sits at table t", i = 1..100, t = 1..10
#              (+ auxiliary variables of the sequential counters)
# Domain:      x[i,t] in {0, 1}
# Constraints: K1 every guest sits at a table        OR_t x[i,t]
#              K2 at most one table per guest        -x[i,t] v -x[i,u]
#              K3 at most 10 guests per table        AtMost_10(x[1..100,t])
#              K4 apart pairs (a,b) of list A        -x[a,t] v -x[b,t]
#              K5 together pairs (a,b) of list B     x[a,t] <-> x[b,t]
#              K6 |#men - #women| <= 3 per table     (full tables: <= 6 of each)
# Objective:   none (satisfaction): find a model (= seating) or prove UNSAT
# Landscape:   2^16780 assignments in the example (1000 x + 15780 auxiliary);
#              CDCL = unit propagation + clause learning + restarts; 10! table
#              symmetries -> optional symmetry-breaking clauses S
# =============================================================================
"""Seating guests at tables as a SAT problem (AI 2026/27, Detyra 2, task 2).

Problem: G guests (gender M or F) sit at T tables with C chairs each
(task: G = 100, T = 10, C = 10) so that
  * the pairs of the "apart" list do not sit at the same table,
  * the pairs of the "together" list sit at the same table,
  * at every table the numbers of men and women differ by at most D (D = 3).

CNF formula; variable x[i,t] means "guest i sits at table t":
  K1  every guest sits at a table        (x[i,1] v x[i,2] v ... v x[i,T])
  K2  at most one table per guest        (-x[i,t] v -x[i,u])            t < u
  K3  at most C guests per table         AtMost_C(x[1,t], ..., x[G,t])
  K4  apart pairs (a, b)                 (-x[a,t] v -x[b,t])
  K5  together pairs (a, b)              (-x[a,t] v x[b,t]) ^ (x[a,t] v -x[b,t])
  K6  gender balance at table t:
      compact (all chairs occupied, G = T*C):
          AtMost_K(men at t) ^ AtMost_K(women at t),  K = floor((C + D) / 2)
      general:  #men - #women <= D  ^  #women - #men <= D, written as
          AtMost_{D+|F|}(x[m,t] for men, -x[f,t] for women)  and symmetric
  S   optional symmetry breaking         -x[g_j,t]  for t > j, j = 1..T, where
      g_1, g_2, ... are the guests by decreasing number of apart pairs
      (tables are interchangeable, so every solution class keeps a member)
AtMost_k is encoded with the sequential counter of Sinz (2005):
(n-1)k auxiliary variables and 2nk + n - 3k - 1 clauses for n literals
(option --cardinality binomial: one clause per k+1 literals, small instances only).

Instance format (one fact per line, '#' starts a comment):
  tables 10
  chairs 10
  max_difference 3
  guest M1 F          (name, gender M = mashkull / F = femer)
  apart M1 M5
  together M2 M7

Usage:  python3 seating_sat.py INSTANCE [--dimacs FILE] [--model FILE] [--no-solve]
                               [--symmetry] [--gender auto|compact|general]
                               [--cardinality sequential|binomial]
"""

import argparse
import itertools
import random
import re
import sys
import time
from collections import OrderedDict, namedtuple

from sat_solver import Solver, parse_model, satisfies, write_dimacs

Instance = namedtuple("Instance", "tables chairs max_diff names genders apart together")

GROUPS = OrderedDict([
    ("K1", "every guest sits at some table"),
    ("K2", "every guest sits at most at one table"),
    ("K3", "at most C guests per table"),
    ("K4", "apart pairs are not at the same table"),
    ("K5", "together pairs are at the same table"),
    ("K6", "gender difference at most D per table"),
    ("S", "symmetry breaking (optional)"),
])

# ------------------------------------------------------------------ instances

_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")


def parse_instance(text):
    tables, chairs, max_diff = 10, 10, 3
    names, genders, index = [], [], {}
    pairs = {"apart": [], "together": []}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        words = line.split()
        key = words[0].lower()

        def fail(message):
            raise ValueError("line %d: %s: %r" % (number, message, raw.strip()))

        if key in ("tables", "chairs", "max_difference"):
            if len(words) != 2 or not re.match(r"^\d+$", words[1]):
                fail("expected '%s <non-negative integer>'" % key)
            value = int(words[1])
            if key == "tables":
                tables = value
            elif key == "chairs":
                chairs = value
            else:
                max_diff = value
        elif key == "guest":
            if len(words) != 3 or not _NAME.match(words[1]):
                fail("expected 'guest <name> <M|F>'")
            gender = words[2].upper()
            if gender not in ("M", "F"):
                fail("gender must be M or F")
            if words[1] in index:
                fail("duplicate guest")
            index[words[1]] = len(names)
            names.append(words[1])
            genders.append(gender)
        elif key in pairs:
            if len(words) != 3:
                fail("expected '%s <guest> <guest>'" % key)
            if words[1] not in index or words[2] not in index:
                fail("unknown guest (guests must be declared first)")
            a, b = index[words[1]], index[words[2]]
            if a == b:
                fail("a pair needs two different guests")
            pairs[key].append((a, b))
        else:
            fail("unknown keyword")
    if tables < 1 or chairs < 1:
        raise ValueError("tables and chairs must be at least 1")
    if not names:
        raise ValueError("no guests")
    if len(names) > tables * chairs:
        raise ValueError("%d guests but only %d chairs: no seating exists"
                         % (len(names), tables * chairs))
    return Instance(tables, chairs, max_diff, names, genders,
                    _unique(pairs["apart"]), _unique(pairs["together"]))


def _unique(pairs):
    seen, out = set(), []
    for a, b in pairs:
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def read_instance(path):
    with open(path) as handle:
        return parse_instance(handle.read())


def format_instance(inst, comment=None):
    lines = []
    if comment:
        lines.extend("# " + line for line in comment.splitlines())
    lines.append("tables %d" % inst.tables)
    lines.append("chairs %d" % inst.chairs)
    lines.append("max_difference %d" % inst.max_diff)
    lines.extend("guest %s %s" % pair for pair in zip(inst.names, inst.genders))
    lines.extend("apart %s %s" % (inst.names[a], inst.names[b]) for a, b in inst.apart)
    lines.extend("together %s %s" % (inst.names[a], inst.names[b]) for a, b in inst.together)
    return "\n".join(lines) + "\n"


def gender_bounds(chairs, max_diff):
    """Men per full table: |m - (C - m)| <= D  <=>  C - K <= m <= K, K = floor((C+D)/2)."""
    k = (chairs + max_diff) // 2
    return chairs - k, k


def random_instance(tables=10, chairs=10, men=50, apart=200, together=30, planted=True,
                    max_diff=3, seed=1, guests=None):
    """Random instance; with planted=True a hidden valid seating is built first and
    the pairs are chosen consistently with it, so the instance is satisfiable."""
    rng = random.Random(seed)
    n = tables * chairs if guests is None else guests
    if not 0 <= men <= n:
        raise ValueError("number of men must be between 0 and the number of guests")
    order = list(range(n))
    rng.shuffle(order)
    genders = ["F"] * n
    for i in order[:men]:
        genders[i] = "M"
    hidden = None
    if planted:
        if n != tables * chairs:
            raise ValueError("planted instances fill all chairs")
        low, high = gender_bounds(chairs, max_diff)
        if not low * tables <= men <= high * tables:
            raise ValueError("no balanced seating exists for %d men" % men)
        per_table = [low] * tables
        for _ in range(men - low * tables):
            per_table[rng.choice([t for t in range(tables) if per_table[t] < high])] += 1
        men_ids = [i for i in range(n) if genders[i] == "M"]
        women_ids = [i for i in range(n) if genders[i] == "F"]
        rng.shuffle(men_ids)
        rng.shuffle(women_ids)
        hidden = [None] * n
        for t in range(tables):
            for _ in range(per_table[t]):
                hidden[men_ids.pop()] = t
            for _ in range(chairs - per_table[t]):
                hidden[women_ids.pop()] = t
    same = [(a, b) for a in range(n) for b in range(a + 1, n)
            if hidden is None or hidden[a] == hidden[b]]
    different = [(a, b) for a in range(n) for b in range(a + 1, n)
                 if hidden is None or hidden[a] != hidden[b]]
    if apart > len(different) or together > len(same):
        raise ValueError("too many pairs requested")
    apart_pairs = rng.sample(different, apart)
    used = set(apart_pairs)
    candidates = [p for p in same if p not in used]
    together_pairs = rng.sample(candidates, together)
    names = ["M%d" % (i + 1) for i in range(n)]
    shuffle = lambda pairs: [(a, b) if rng.random() < 0.5 else (b, a) for a, b in sorted(pairs)]
    inst = Instance(tables, chairs, max_diff, names, genders,
                    shuffle(apart_pairs), shuffle(together_pairs))
    return inst, hidden


# -------------------------------------------------------------------- encoding

def symmetry_order(inst):
    """Guests by decreasing number of apart pairs (ties: input order).

    The tables are interchangeable, so for ANY fixed order g_1, g_2, ... of the
    guests some solution puts g_j at a table <= j (relabel the tables in the
    order in which they first appear along g_1, g_2, ...).  The clauses S use
    this order; the most constrained guests come first.
    """
    degree = [0] * len(inst.names)
    for a, b in inst.apart:
        degree[a] += 1
        degree[b] += 1
    return sorted(range(len(inst.names)), key=lambda i: (-degree[i], i))


def canonical_seating(seating, order):
    """Relabel the tables in the order of their first appearance along `order`."""
    labels = {}
    for i in order:
        labels.setdefault(seating[i], len(labels))
    return [labels[t] for t in seating]


class Encoding(object):
    """CNF formula of an instance.  x(i, t) is the variable of guest i at table t
    (0-based arguments, DIMACS number i*T + t + 1).

    cardinality = "sequential" (default): AtMost_k with the sequential counter;
    cardinality = "binomial": AtMost_k directly by definition, one clause
    (-l_1 v ... v -l_{k+1}) for every k+1 of the literals - no auxiliary
    variables, but C(n, k+1) clauses, so only for small instances.
    """

    def __init__(self, inst, gender="auto", symmetry=False, cardinality="sequential"):
        full = len(inst.names) == inst.tables * inst.chairs
        if gender == "auto":
            gender = "compact" if full else "general"
        if gender == "compact" and not full:
            raise ValueError("the compact gender encoding needs all chairs occupied")
        if gender not in ("compact", "general"):
            raise ValueError("unknown gender encoding %r" % gender)
        if cardinality not in ("sequential", "binomial"):
            raise ValueError("unknown cardinality encoding %r" % cardinality)
        if cardinality == "binomial":
            total = sum(c for c, _ in expected_sizes(inst, gender, symmetry,
                                                     cardinality).values())
            if total > BINOMIAL_LIMIT:
                raise ValueError("the binomial encoding would need %d clauses; use the "
                                 "sequential counter" % total)
        self.inst = inst
        self.gender = gender
        self.symmetry = symmetry
        self.cardinality = cardinality
        self.num_x = len(inst.names) * inst.tables
        self.num_vars = self.num_x
        self.clauses = []
        self.sizes = OrderedDict((key, [0, 0]) for key in GROUPS)  # [clauses, aux vars]
        self._build()

    def x(self, i, t):
        return i * self.inst.tables + t + 1

    def _add(self, clause, group):
        self.clauses.append(clause)
        self.sizes[group][0] += 1

    def _new_var(self, group):
        self.num_vars += 1
        self.sizes[group][1] += 1
        return self.num_vars

    def at_most(self, lits, k, group):
        """Sequential counter (Sinz 2005): at most k of the literals are true.
        s[i][j] (prefix lits[0..i], j+1) is forced true when at least j+1 of
        lits[0..i] are true; the clauses (-l_i v -s[i-1][k-1]) forbid k+1."""
        n = len(lits)
        if k >= n:
            return
        if k == 0 or self.cardinality == "binomial":
            for subset in itertools.combinations(lits, k + 1):
                self._add([-lit for lit in subset], group)
            return
        s = [[self._new_var(group) for _ in range(k)] for _ in range(n - 1)]
        self._add([-lits[0], s[0][0]], group)
        for j in range(1, k):
            self._add([-s[0][j]], group)
        for i in range(1, n - 1):
            self._add([-lits[i], s[i][0]], group)
            self._add([-s[i - 1][0], s[i][0]], group)
            for j in range(1, k):
                self._add([-lits[i], -s[i - 1][j - 1], s[i][j]], group)
                self._add([-s[i - 1][j], s[i][j]], group)
            self._add([-lits[i], -s[i - 1][k - 1]], group)
        self._add([-lits[n - 1], -s[n - 2][k - 1]], group)

    def _build(self):
        inst = self.inst
        guests = range(len(inst.names))
        tables = range(inst.tables)
        x = self.x
        for i in guests:                                            # K1
            self._add([x(i, t) for t in tables], "K1")
        for i in guests:                                            # K2
            for t, u in itertools.combinations(tables, 2):
                self._add([-x(i, t), -x(i, u)], "K2")
        for t in tables:                                            # K3
            self.at_most([x(i, t) for i in guests], inst.chairs, "K3")
        for a, b in inst.apart:                                     # K4
            for t in tables:
                self._add([-x(a, t), -x(b, t)], "K4")
        for a, b in inst.together:                                  # K5
            for t in tables:
                self._add([-x(a, t), x(b, t)], "K5")
                self._add([x(a, t), -x(b, t)], "K5")
        men = [i for i in guests if inst.genders[i] == "M"]
        women = [i for i in guests if inst.genders[i] == "F"]
        for t in tables:                                            # K6
            if self.gender == "compact":
                _, k = gender_bounds(inst.chairs, inst.max_diff)
                self.at_most([x(i, t) for i in men], k, "K6")
                self.at_most([x(i, t) for i in women], k, "K6")
            else:
                self.at_most([x(i, t) for i in men] + [-x(i, t) for i in women],
                             inst.max_diff + len(women), "K6")
                self.at_most([x(i, t) for i in women] + [-x(i, t) for i in men],
                             inst.max_diff + len(men), "K6")
        if self.symmetry:                                           # S
            self.order = symmetry_order(inst)
            for j, i in enumerate(self.order[:inst.tables]):
                for t in range(j + 1, inst.tables):
                    self._add([-x(i, t)], "S")

    def decode(self, model):
        """Table of every guest from a model; ValueError if not exactly one."""
        seating = []
        for i in range(len(self.inst.names)):
            tables = [t for t in range(self.inst.tables) if model[self.x(i, t)]]
            if len(tables) != 1:
                raise ValueError("guest %s is at %d tables" % (self.inst.names[i], len(tables)))
            seating.append(tables[0])
        return seating

    def comments(self):
        inst = self.inst
        lines = ["Seating problem: %d guests, %d tables x %d chairs, max gender difference %d"
                 % (len(inst.names), inst.tables, inst.chairs, inst.max_diff),
                 "variable x(i,t) = (i-1)*%d + t : guest i (1..%d) sits at table t (1..%d)"
                 % (inst.tables, len(inst.names), inst.tables),
                 "variables > %d (if any) are auxiliary (sequential counters)" % self.num_x,
                 "gender encoding: %s, cardinality encoding: %s, symmetry breaking: %s"
                 % (self.gender, self.cardinality, "yes" if self.symmetry else "no")]
        if self.symmetry:
            lines.append("symmetry breaking: guest %s sits at a table <= j for j = 1..%d"
                         % (", ".join("%d" % (i + 1) for i in self.order[:inst.tables]),
                            min(len(inst.names), inst.tables)))
        lines.extend("guest %d = %s (%s)" % (i + 1, name, gender)
                     for i, (name, gender) in enumerate(zip(inst.names, inst.genders)))
        return lines


def comb(n, k):
    """Binomial coefficient (math.comb is not available in Python 3.6)."""
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    value = 1
    for i in range(1, k + 1):
        value = value * (n - k + i) // i
    return value


BINOMIAL_LIMIT = 2000000


def expected_sizes(inst, gender="auto", symmetry=False, cardinality="sequential"):
    """Closed-form clause and auxiliary-variable counts of every group."""
    g, t, c, d = len(inst.names), inst.tables, inst.chairs, inst.max_diff
    if gender == "auto":
        gender = "compact" if g == t * c else "general"

    def seq(n, k):  # (clauses, aux) of AtMost_k over n literals
        if k >= n:
            return 0, 0
        if k == 0 or cardinality == "binomial":
            return comb(n, k + 1), 0
        return 2 * n * k + n - 3 * k - 1, (n - 1) * k

    men = sum(1 for x in inst.genders if x == "M")
    women = g - men
    sizes = OrderedDict()
    sizes["K1"] = (g, 0)
    sizes["K2"] = (g * t * (t - 1) // 2, 0)
    cap = seq(g, c)
    sizes["K3"] = (t * cap[0], t * cap[1])
    sizes["K4"] = (t * len(inst.apart), 0)
    sizes["K5"] = (2 * t * len(inst.together), 0)
    if gender == "compact":
        k = gender_bounds(c, d)[1]
        parts = [seq(men, k), seq(women, k)]
    else:
        parts = [seq(g, d + women), seq(g, d + men)]
    sizes["K6"] = (t * sum(p[0] for p in parts), t * sum(p[1] for p in parts))
    sizes["S"] = (sum(t - 1 - i for i in range(min(g, t))) if symmetry else 0, 0)
    return sizes


# ------------------------------------------------------------------ checking

def check_seating(inst, seating):
    """Independent check of a seating (table index per guest); list of violations."""
    problems = []
    if len(seating) != len(inst.names):
        return ["seating has %d entries for %d guests" % (len(seating), len(inst.names))]
    for i, t in enumerate(seating):
        if not 0 <= t < inst.tables:
            problems.append("%s has no valid table" % inst.names[i])
    if problems:
        return problems
    for t in range(inst.tables):
        members = [i for i, s in enumerate(seating) if s == t]
        men = sum(1 for i in members if inst.genders[i] == "M")
        women = len(members) - men
        if len(members) > inst.chairs:
            problems.append("table %d has %d guests" % (t + 1, len(members)))
        if abs(men - women) > inst.max_diff:
            problems.append("table %d has %d men and %d women" % (t + 1, men, women))
    for a, b in inst.apart:
        if seating[a] == seating[b]:
            problems.append("%s and %s sit together" % (inst.names[a], inst.names[b]))
    for a, b in inst.together:
        if seating[a] != seating[b]:
            problems.append("%s and %s sit apart" % (inst.names[a], inst.names[b]))
    return problems


def together_groups(inst):
    """Connected components of the together relation (union-find)."""
    parent = list(range(len(inst.names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in inst.together:
        parent[find(a)] = find(b)
    groups = {}
    for i in range(len(inst.names)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g))


# ----------------------------------------------------------------- solving

SolveResult = namedtuple("SolveResult", "status seating problems encoding stats seconds "
                                        "encode_seconds")


def solve(inst, gender="auto", symmetry=False, time_limit=None, model=None,
          cardinality="sequential"):
    """Encode, solve (built-in CDCL unless a model is given) and check."""
    t0 = time.time()
    enc = Encoding(inst, gender, symmetry, cardinality)
    t1 = time.time()
    stats = {}
    if model is None:
        solver = Solver(enc.num_vars, enc.clauses)
        result = solver.solve(time_limit=time_limit)
        stats = dict(solver.stats)
        model = solver.model if result else None
        status = {True: "SAT", False: "UNSAT", None: "UNKNOWN"}[result]
    else:
        status = "SAT"
    seating = problems = None
    if model is not None:
        if not satisfies(model, enc.clauses):
            raise RuntimeError("the model does not satisfy the CNF formula")
        seating = enc.decode(model)
        problems = check_seating(inst, seating)
    return SolveResult(status, seating, problems, enc, stats, time.time() - t1, t1 - t0)


# --------------------------------------------------------------------- CLI

def seating_lines(inst, seating):
    lines = []
    for t in range(inst.tables):
        members = [i for i, s in enumerate(seating) if s == t]
        men = sum(1 for i in members if inst.genders[i] == "M")
        lines.append("table %2d  (%d M, %d F): %s" % (
            t + 1, men, len(members) - men,
            " ".join("%s(%s)" % (inst.names[i], inst.genders[i]) for i in members)))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Seat guests at tables: encode the problem as CNF and solve it.")
    parser.add_argument("instance", help="instance file (see the module documentation)")
    parser.add_argument("--dimacs", metavar="FILE", help="write the CNF formula in DIMACS format")
    parser.add_argument("--model", metavar="FILE",
                        help="read the model from the output of an external SAT solver "
                             "instead of solving with the built-in solver")
    parser.add_argument("--no-solve", action="store_true", help="only build (and write) the formula")
    parser.add_argument("--symmetry", action="store_true",
                        help="add the symmetry-breaking clauses S")
    parser.add_argument("--gender", default="auto", choices=("auto", "compact", "general"),
                        help="encoding of the gender constraint (default auto)")
    parser.add_argument("--cardinality", default="sequential", choices=("sequential", "binomial"),
                        help="encoding of AtMost_k (default sequential; binomial only for "
                             "small instances)")
    parser.add_argument("--time-limit", type=float, default=600.0,
                        help="time limit of the built-in solver in seconds (default 600)")
    args = parser.parse_args(argv)

    try:
        inst = read_instance(args.instance)
        enc = Encoding(inst, args.gender, args.symmetry, args.cardinality)
    except (OSError, ValueError) as err:
        print("error: %s" % err, file=sys.stderr)
        return 2
    men = sum(1 for g in inst.genders if g == "M")
    print("Instance: %s" % args.instance)
    print("  %d guests (%d M, %d F), %d tables x %d chairs, max difference %d, "
          "%d apart pairs, %d together pairs"
          % (len(inst.names), men, len(inst.names) - men, inst.tables, inst.chairs,
             inst.max_diff, len(inst.apart), len(inst.together)))
    print("Formula: %d variables (%d x + %d auxiliary), %d clauses, gender encoding %s, "
          "cardinality %s%s"
          % (enc.num_vars, enc.num_x, enc.num_vars - enc.num_x, len(enc.clauses),
             enc.gender, enc.cardinality, ", symmetry breaking" if args.symmetry else ""))
    for key, (clauses, aux) in enc.sizes.items():
        if clauses or aux or key != "S":
            print("  %-2s %-40s %7d clauses %7d aux" % (key, GROUPS[key], clauses, aux))
    if args.dimacs:
        write_dimacs(args.dimacs, enc.num_vars, enc.clauses, enc.comments())
        print("written: %s" % args.dimacs)
    if args.no_solve:
        return 0

    model = None
    if args.model:
        with open(args.model) as handle:
            model = parse_model(handle.read(), enc.num_vars)
        if model is None:
            print("\nExternal solver: UNSAT - no seating satisfies the constraints.")
            return 1
    res = solve(inst, args.gender, args.symmetry, args.time_limit, model, args.cardinality)
    if res.stats:
        print("Solver:  %s in %.2f s (%d decisions, %d conflicts, %d propagations)"
              % (res.status, res.seconds, res.stats["decisions"], res.stats["conflicts"],
                 res.stats["propagations"]))
    if res.status == "UNSAT":
        print("\nUNSAT: no seating satisfies all constraints.")
        return 1
    if res.status != "SAT":
        print("\nNo answer within the time limit.")
        return 3
    print("Check:   %s" % ("all constraints satisfied" if not res.problems
                           else "; ".join(res.problems)))
    print()
    for line in seating_lines(inst, res.seating):
        print(line)
    return 0 if not res.problems else 4


if __name__ == "__main__":
    sys.exit(main())
