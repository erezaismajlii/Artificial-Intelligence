#!/usr/bin/env python3
"""Small CDCL SAT solver in pure Python (AI 2026/27, Detyra 2, task 2).

The seating formulas of task 2 are CNF formulas; any SAT solver can solve
them (seating_sat.py writes them in DIMACS format, e.g. for MiniSat).  To keep
the project self-contained (Python standard library only) this module
implements a conflict-driven clause-learning (CDCL) solver, i.e. the DPLL
procedure (AIMA 3rd ed. 7.6.1) extended with

  * unit propagation with two watched literals (binary clauses are kept in
    separate implication lists),
  * 1UIP conflict analysis with learned-clause minimisation and
    non-chronological backtracking,
  * VSIDS variable activities and phase saving,
  * Luby restarts and periodic deletion of learned clauses with a high LBD.

References: Marques-Silva & Sakallah 1999 (GRASP), Moskewicz et al. 2001
(Chaff), Een & Sorensson 2003 (MiniSat), Audemard & Simon 2009 (LBD).

Literals follow the DIMACS convention: v means "variable v is true",
-v means "variable v is false" (v = 1 .. num_vars).
"""

import heapq
import time

UNDEF, TRUE, FALSE = 0, 1, -1


def luby(i):
    """Element i (0-based) of the Luby sequence 1 1 2 1 1 2 4 1 1 2 1 1 2 4 8 ..."""
    size, seq = 1, 0
    while size < i + 1:
        seq += 1
        size = 2 * size + 1
    while size - 1 != i:
        size = (size - 1) >> 1
        seq -= 1
        i %= size
    return 1 << seq


class Solver(object):
    """CDCL solver.  solve() returns True (model in .model), False or None (limit)."""

    def __init__(self, num_vars, clauses=()):
        if num_vars < 0:
            raise ValueError("negative number of variables")
        self.num_vars = num_vars
        size = 2 * num_vars + 1
        # Literal-indexed lists use Python's negative indices: literal l > 0 is
        # stored at index l, literal -l at index size - l (n+1 .. 2n).
        self.val = [UNDEF] * size
        self.watches = [[] for _ in range(size)]   # false literal -> clauses (len >= 3)
        self.bins = [[] for _ in range(size)]      # false literal -> [(implied, clause)]
        n1 = num_vars + 1
        self.level = [0] * n1
        self.reason = [-1] * n1
        self.activity = [0.0] * n1
        self.phase = [False] * n1
        self.seen = [False] * n1
        self.heap = [(0.0, v) for v in range(1, n1)]
        self.var_inc = 1.0
        self.var_decay = 0.95
        self.trail = []
        self.trail_lim = []
        self.qhead = 0
        self.clauses = []      # clause index -> literal list (None when deleted)
        self.is_learnt = []
        self.lbd = []
        self.num_learnts = 0
        self.max_learnts = None
        self.ok = True
        self.model = None
        self.stats = {"decisions": 0, "conflicts": 0, "propagations": 0,
                      "restarts": 0, "learned": 0, "deleted": 0}
        for clause in clauses:
            if not self.add_clause(clause):
                break

    # ------------------------------------------------------------- clauses

    def add_clause(self, literals):
        """Add a clause (at decision level 0).  Returns False if the formula became UNSAT."""
        if not self.ok:
            return False
        self._cancel_until(0)
        val = self.val
        present = set()
        clause = []
        for lit in literals:
            if lit == 0 or abs(lit) > self.num_vars:
                raise ValueError("invalid literal %r" % (lit,))
            if -lit in present:
                return True                      # tautology
            if lit in present:
                continue
            value = val[lit]
            if value == TRUE:
                return True                      # already satisfied at level 0
            if value == FALSE:
                continue                         # literal false at level 0
            present.add(lit)
            clause.append(lit)
        if not clause:
            self.ok = False
            return False
        if len(clause) == 1:
            self._enqueue(clause[0], -1)
            if self.propagate() is not None:
                self.ok = False
                return False
            return True
        self._attach(clause, False, 0)
        return True

    def _attach(self, clause, learnt, lbd):
        index = len(self.clauses)
        self.clauses.append(clause)
        self.is_learnt.append(learnt)
        self.lbd.append(lbd)
        if learnt:
            self.num_learnts += 1
        if len(clause) == 2:
            self.bins[clause[0]].append((clause[1], index))
            self.bins[clause[1]].append((clause[0], index))
        else:
            self.watches[clause[0]].append(index)
            self.watches[clause[1]].append(index)
        return index

    # ---------------------------------------------------------- assignment

    def _enqueue(self, lit, reason):
        var = lit if lit > 0 else -lit
        self.val[lit] = TRUE
        self.val[-lit] = FALSE
        self.level[var] = len(self.trail_lim)
        self.reason[var] = reason
        self.trail.append(lit)

    def propagate(self):
        """Unit propagation; returns the index of a conflicting clause or None."""
        val = self.val
        trail = self.trail
        clauses = self.clauses
        watches = self.watches
        bins = self.bins
        level = self.level
        reason = self.reason
        current = len(self.trail_lim)
        start = self.qhead
        while self.qhead < len(trail):
            false_lit = -trail[self.qhead]
            self.qhead += 1
            for implied, index in bins[false_lit]:
                value = val[implied]
                if value == TRUE:
                    continue
                if value == FALSE:
                    self.stats["propagations"] += self.qhead - start
                    self.qhead = len(trail)
                    return index
                var = implied if implied > 0 else -implied
                val[implied] = TRUE
                val[-implied] = FALSE
                level[var] = current
                reason[var] = index
                trail.append(implied)
            watch_list = watches[false_lit]
            i = j = 0
            end = len(watch_list)
            while i < end:
                index = watch_list[i]
                i += 1
                clause = clauses[index]
                if clause is None:
                    continue                     # deleted clause: drop the watch
                if clause[0] == false_lit:
                    clause[0] = clause[1]
                    clause[1] = false_lit
                first = clause[0]
                if val[first] == TRUE:
                    watch_list[j] = index
                    j += 1
                    continue
                for k in range(2, len(clause)):
                    other = clause[k]
                    if val[other] != FALSE:
                        clause[1] = other
                        clause[k] = false_lit
                        watches[other].append(index)
                        break
                else:
                    watch_list[j] = index
                    j += 1
                    if val[first] == FALSE:      # conflict
                        while i < end:
                            watch_list[j] = watch_list[i]
                            j += 1
                            i += 1
                        del watch_list[j:]
                        self.stats["propagations"] += self.qhead - start
                        self.qhead = len(trail)
                        return index
                    var = first if first > 0 else -first
                    val[first] = TRUE
                    val[-first] = FALSE
                    level[var] = current
                    reason[var] = index
                    trail.append(first)
            del watch_list[j:]
        self.stats["propagations"] += self.qhead - start
        return None

    def _cancel_until(self, target):
        if len(self.trail_lim) <= target:
            return
        trail = self.trail
        val = self.val
        reason = self.reason
        phase = self.phase
        activity = self.activity
        heap = self.heap
        start = self.trail_lim[target]
        for i in range(len(trail) - 1, start - 1, -1):
            lit = trail[i]
            var = lit if lit > 0 else -lit
            val[lit] = UNDEF
            val[-lit] = UNDEF
            phase[var] = lit > 0
            reason[var] = -1
            heapq.heappush(heap, (-activity[var], var))
        del trail[start:]
        del self.trail_lim[target:]
        self.qhead = start
        if len(heap) > 3 * self.num_vars + 1000:
            self._rebuild_heap()

    def _rebuild_heap(self):
        activity = self.activity
        self.heap = [(-activity[v], v) for v in range(1, self.num_vars + 1)
                     if self.val[v] == UNDEF]
        heapq.heapify(self.heap)

    def _bump(self, var):
        value = self.activity[var] + self.var_inc
        self.activity[var] = value
        if value > 1e100:
            self.activity = [a * 1e-100 for a in self.activity]
            self.var_inc *= 1e-100
            self._rebuild_heap()

    def _pick_branch(self):
        heap = self.heap
        val = self.val
        while heap:
            var = heapq.heappop(heap)[1]
            if val[var] == UNDEF:
                return var if self.phase[var] else -var
        return 0

    # ------------------------------------------------------------ learning

    def _analyze(self, conflict):
        """1UIP learning: returns (learned clause, backtrack level, LBD)."""
        seen = self.seen
        level = self.level
        reason = self.reason
        clauses = self.clauses
        trail = self.trail
        current = len(self.trail_lim)
        learnt = [0]
        pending = 0
        lit = 0
        index = len(trail) - 1
        clause = clauses[conflict]
        while True:
            for q in clause:
                if q == lit:
                    continue
                var = q if q > 0 else -q
                if not seen[var] and level[var] > 0:
                    seen[var] = True
                    self._bump(var)
                    if level[var] >= current:
                        pending += 1
                    else:
                        learnt.append(q)
            while True:
                lit = trail[index]
                index -= 1
                if seen[lit if lit > 0 else -lit]:
                    break
            var = lit if lit > 0 else -lit
            seen[var] = False
            pending -= 1
            if pending == 0:
                break
            clause = clauses[reason[var]]
        learnt[0] = -lit
        # minimisation: drop a literal whose reason only contains literals of
        # the learned clause (or level-0 literals)
        marked = learnt[1:]
        j = 1
        for i in range(1, len(learnt)):
            q = learnt[i]
            var = q if q > 0 else -q
            r = reason[var]
            if r < 0:
                learnt[j] = q
                j += 1
                continue
            for x in clauses[r]:
                other = x if x > 0 else -x
                if other != var and not seen[other] and level[other] > 0:
                    learnt[j] = q
                    j += 1
                    break
        del learnt[j:]
        for q in marked:
            seen[q if q > 0 else -q] = False
        if len(learnt) == 1:
            backtrack = 0
        else:
            best = 1
            for i in range(2, len(learnt)):
                if level[abs(learnt[i])] > level[abs(learnt[best])]:
                    best = i
            learnt[1], learnt[best] = learnt[best], learnt[1]
            backtrack = level[abs(learnt[1])]
        lbd = len(set(level[abs(q)] for q in learnt))
        return learnt, backtrack, lbd

    def _reduce_db(self):
        """Delete half of the learned clauses with the highest LBD (keep LBD <= 2)."""
        locked = set()
        for lit in self.trail:
            r = self.reason[abs(lit)]
            if r >= 0:
                locked.add(r)
        candidates = [i for i, c in enumerate(self.clauses)
                      if c is not None and self.is_learnt[i] and len(c) > 2
                      and self.lbd[i] > 2 and i not in locked]
        candidates.sort(key=lambda i: (self.lbd[i], len(self.clauses[i])))
        for i in candidates[len(candidates) // 2:]:
            self.clauses[i] = None
            self.num_learnts -= 1
            self.stats["deleted"] += 1
        self.max_learnts *= 1.1

    # --------------------------------------------------------------- search

    def solve(self, time_limit=None, conflict_limit=None):
        """True = satisfiable (model in self.model), False = unsatisfiable,
        None = time or conflict limit reached."""
        self.model = None
        if not self.ok:
            return False
        self._cancel_until(0)
        if self.propagate() is not None:
            self.ok = False
            return False
        if self.max_learnts is None:
            self.max_learnts = max(2000.0, len(self.clauses) / 3.0)
        deadline = None if time_limit is None else time.time() + time_limit
        conflicts_start = self.stats["conflicts"]
        restarts = 0
        while True:
            status = self._search(100 * luby(restarts), deadline, conflict_limit,
                                  conflicts_start)
            if status == "restart":
                restarts += 1
                self.stats["restarts"] += 1
                continue
            if status == "limit":
                return None
            return status

    def _search(self, budget, deadline, conflict_limit, conflicts_start):
        stats = self.stats
        local = 0
        while True:
            conflict = self.propagate()
            if conflict is not None:
                stats["conflicts"] += 1
                local += 1
                if not self.trail_lim:
                    self.ok = False
                    return False
                learnt, backtrack, lbd = self._analyze(conflict)
                self._cancel_until(backtrack)
                if len(learnt) == 1:
                    self._enqueue(learnt[0], -1)
                else:
                    self._enqueue(learnt[0], self._attach(learnt, True, lbd))
                stats["learned"] += 1
                self.var_inc /= self.var_decay
                if conflict_limit is not None and \
                        stats["conflicts"] - conflicts_start >= conflict_limit:
                    self._cancel_until(0)
                    return "limit"
                if deadline is not None and (stats["conflicts"] & 127) == 0 and \
                        time.time() > deadline:
                    self._cancel_until(0)
                    return "limit"
                continue
            if local >= budget:
                self._cancel_until(0)
                return "restart"
            if self.num_learnts - len(self.trail) >= self.max_learnts:
                self._reduce_db()
            lit = self._pick_branch()
            if lit == 0:
                self.model = [False] + [self.val[v] == TRUE
                                        for v in range(1, self.num_vars + 1)]
                self._cancel_until(0)
                return True
            stats["decisions"] += 1
            if deadline is not None and (stats["decisions"] & 1023) == 0 and \
                    time.time() > deadline:
                self._cancel_until(0)
                return "limit"
            self.trail_lim.append(len(self.trail))
            self._enqueue(lit, -1)


def satisfies(model, clauses):
    """True if the model (list of booleans indexed by variable) satisfies all clauses."""
    return all(any(model[lit] if lit > 0 else not model[-lit] for lit in clause)
               for clause in clauses)


# ----------------------------------------------------------------- DIMACS

def write_dimacs(path, num_vars, clauses, comments=()):
    with open(path, "w") as handle:
        for line in comments:
            handle.write("c %s\n" % line if line else "c\n")
        handle.write("p cnf %d %d\n" % (num_vars, len(clauses)))
        for clause in clauses:
            handle.write(" ".join(str(lit) for lit in clause) + " 0\n")


def read_dimacs(text):
    """Return (num_vars, clauses) from DIMACS CNF text."""
    num_vars = None
    clauses = []
    current = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("c") or line.startswith("%"):
            continue
        if line.startswith("p"):
            parts = line.split()
            if len(parts) != 4 or parts[1] != "cnf":
                raise ValueError("bad problem line: %r" % line)
            num_vars = int(parts[2])
            continue
        for token in line.split():
            lit = int(token)
            if lit == 0:
                clauses.append(current)
                current = []
            else:
                current.append(lit)
    if current:
        clauses.append(current)
    if num_vars is None:
        raise ValueError("missing 'p cnf' line")
    return num_vars, clauses


def parse_model(text, num_vars):
    """Model from SAT-solver output: MiniSat result file ("SAT" + literals) or
    competition format ("s SATISFIABLE" + "v" lines).  None if UNSAT."""
    model = [False] * (num_vars + 1)
    found = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("c"):
            continue
        upper = line.upper()
        if "UNSAT" in upper:
            return None
        if upper in ("SAT", "SATISFIABLE") or upper.startswith("S "):
            continue
        if line.startswith("v") or line.startswith("V"):
            line = line[1:]
        for token in line.split():
            lit = int(token)
            if lit != 0 and abs(lit) <= num_vars:
                model[abs(lit)] = lit > 0
                found = True
    if not found:
        raise ValueError("no model found in solver output")
    return model
