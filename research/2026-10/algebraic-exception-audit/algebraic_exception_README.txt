EXCEPTIONAL ALGEBRAIC ZERO AUDIT

Contents
  certified_tree.py: the supplied exact tree engine, unchanged.
  algebraic_exception_audit.py: a wrapper adding an algebraic-integrality filter.
  algebraic_exception_audit_results.json: actual results for five pairs.

Requires Python 3 and SymPy.
Run:
  python algebraic_exception_audit.py 3:5 5:7 5:11 5:19 7:9 --output results.json

Mathematical scope
If 0<b<k and (1+a*x^b+x^k) divides a nonzero 0-1 polynomial,
then a is an algebraic integer: it is a coefficient of a monic factor
whose roots are algebraic integers. Accordingly an irreducible primitive
integer polynomial of positive leading coefficient greater than 1 cannot
be the minimal polynomial of an admissible parameter for a FINITE
polynomial factorization.

The wrapper applies this filter to isolated algebraic zero branches after
the engine has checked feasibility of the preceding finite prefix. It
retains monic factors and invokes the original exact algebraic continuation
for them. Every generic branch is still processed by the original engine.
The wrapper is NOT an independent checker.

A pruned nonintegral branch need not have an immediate finite-prefix
contradiction. The exclusion uses that the desired cofactor is a polynomial.
These computations do NOT establish the universal odd-b theorem.
The five complete runs encounter no monic exceptional factor requiring
continuation. No conclusion for untested pairs is asserted.
