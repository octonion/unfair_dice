# One-gap theorem and local gap matching

Start with `ONE_GAP_PROOF.md`. It contains the complete proof, its boundary audit, the local multi-gap extension, and explicit limits of the result.

`propagate.py` is a supplementary exact necessary-constraint propagator. It enumerates binary mirrored prefixes at the first missing coefficient and tests the forbidden strict reflected split. All sign tests use exact rational Bernstein coefficients on 0<x<1; no floating-point root finding is used.

Run with Python 3 and SymPy:

    python propagate.py --maxh 16

The script writes `propagation_results.json` into its own directory. `propagation_output.txt` records the run used in this audit. `verification_summary.txt` gives the total case count and the result of rerunning the earlier audit.

The 87 finite tests are corroboration. They do not replace the unrestricted-degree proof, and the code is not a formal proof assistant. A propagation failure would mean only that the implemented rules stalled, not that an unfair factorization existed.

The h=1 test uses a depth-two binary branch justified analytically in Section 5 of the proof; exchanging the factors covers the other branch. For h>=2, factor exchange normalizes a_1=1.

The full unfair conjecture and the uniform multi-gap matching problem are not proved here. No literature-priority claim is made.
