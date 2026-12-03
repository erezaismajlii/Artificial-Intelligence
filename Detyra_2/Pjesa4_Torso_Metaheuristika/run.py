#!/usr/bin/env python3
"""Run one method on one official graph and write a submission JSON.
  python3 run.py [graph=easy] [method=GRASP] [seconds=60] [seed=1] [--verbose]
graph: easy | medium | hard; method: HC-random HC HC-restarts SA TS GRASP VNS Hibrid GA
GA-memetic; --verbose prints every new best permutation (step log)."""
import sys
import torso as T
import search as S

args = [a for a in sys.argv[1:] if a != "--verbose"]
if "--verbose" in sys.argv:
    S.LOG[0] = lambda text: print(text, flush=True)
level = args[0] if len(args) > 0 else "easy"
method = args[1] if len(args) > 1 else "GRASP"
seconds = float(args[2]) if len(args) > 2 else 60.0
seed = int(args[3]) if len(args) > 3 else 1
graph = T.read_graph("data/%s.gr" % level)
run = S.METHODS[method](graph, seconds, seed)
vectors = run.archive.decision_vectors()
out = "my_%s_%s.json" % (level, method)
T.write_submission(out, T.PROBLEM_IDS[level], vectors, name="Erëza Ismajli")
points, hv = T.score_submission(graph, T.read_submission(out))
degs = T.elimination_degrees(graph, T.min_degree_order(graph))
base = 1.0 - sum(T.torso_widths(degs)) / float(graph.n * graph.n)
print("%s %s: %d vectors, HV/n^2 %.6f (min-degree alone: %.6f), official score %d, written %s"
      % (level, method, len(points), hv, base, T.official_submission_score(graph, T.read_submission(out)), out))
