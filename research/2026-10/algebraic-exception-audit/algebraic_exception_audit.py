#!/usr/bin/env python3
"""Exact arithmetic pruning of exceptional zeros in certified_tree.py.

This is NOT an independent checker: it uses the supplied exact tree engine.
The new filter uses a necessary condition for a FINITE polynomial cofactor:
    1+a*x**b+x**k divides a monic integer polynomial ==> a is an algebraic integer.
An irreducible primitive integer polynomial with positive leading coefficient
larger than one therefore cannot be the minimal polynomial of a viable a.
Pruning such a point does not assert a finite-prefix contradiction at that a.

Run beside certified_tree.py, for example:
    python algebraic_exception_audit.py 3:5 5:7 5:11 7:9 --output audit.json
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import time
from typing import Any


def parse_pair(value: str) -> tuple[int, int]:
    try:
        b, k = (int(s) for s in value.split(':'))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError('Use b:k with positive integers.') from exc
    if not 0 < b < k:
        raise argparse.ArgumentTypeError('Require 0 < b < k.')
    return b, k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', nargs='+', type=parse_pair)
    parser.add_argument('--engine', type=Path,
                        default=Path(__file__).with_name('certified_tree.py'))
    parser.add_argument('--cap', type=int, default=35,
                        help='Generic search cap in multiples of k (default: 35).')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.engine.is_file():
        parser.error(f'Engine not found: {args.engine}')
    if args.cap < 1:
        parser.error('--cap must be positive')
    spec = importlib.util.spec_from_file_location('supplied_tree_engine', args.engine)
    if spec is None or spec.loader is None:
        raise RuntimeError('Could not load the supplied tree engine.')
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    original_alg_branch = ct.alg_branch
    original_point = ct.AlgPoint
    reports: list[dict[str, Any]] = []
    for b, k in args.pairs:
        candidates: dict[str, int] = {}
        feasible_candidates: dict[str, int] = {}
        pruned: dict[str, int] = {}
        retained: dict[str, int] = {}

        def primitive(m: Any) -> Any:
            m = m.clear_denoms()[1].primitive()[1]
            return -m if m.LC() < 0 else m

        class AuditedPoint(original_point):
            def __init__(self, m: Any, lo: Any, hi: Any) -> None:
                super().__init__(m, lo, hi)
                key = str(primitive(m).as_expr())
                candidates[key] = candidates.get(key, 0) + 1

        def integral_only(pt: Any, values: Any, b_: int, k_: int,
                          cap: int, stats: Any) -> Any:
            # The original engine has already checked feasibility at pt.
            m = primitive(pt.m)
            key = str(m.as_expr())
            feasible_candidates[key] = feasible_candidates.get(key, 0) + 1
            if m.LC() != 1:
                pruned[key] = pruned.get(key, 0) + 1
                return []
            retained[key] = retained.get(key, 0) + 1
            return original_alg_branch(pt, values, b_, k_, cap, stats)

        ct.AlgPoint = AuditedPoint
        ct.alg_branch = integral_only
        start = time.monotonic()
        stats = ct.run(b, k, cap_mult=args.cap)
        report = {
            'b': b, 'k': k, 'cap_multiplier': args.cap,
            'verdict': ('no finite polynomial cofactor: all generic branches die '
                        'and every algebraic branch is excluded'
                        if not stats['survivors'] else 'not decided'),
            'generic_branches_dead': stats['generic_dead'],
            'max_generic_death_index': stats['max_dead_depth'],
            'candidate_factors_before_feasibility_test': candidates,
            'candidate_factors_after_feasibility_test': feasible_candidates,
            'nonintegral_factors_pruned': pruned,
            'monic_factors_requiring_continuation': retained,
            'survivors': repr(stats['survivors']),
            'elapsed_seconds': round(time.monotonic() - start, 3),
        }
        reports.append(report)
        print(json.dumps(report, indent=2), flush=True)
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
