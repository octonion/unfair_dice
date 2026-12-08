"""Exact combinatorial verification of the finite degree <=11 part of the
three-isolated-hole theorem. Unit closure uses only nonnegative convolution
and coefficients equal to one; exceptional supports have explicit proofs.
"""

from itertools import combinations
import argparse
import json
from pathlib import Path

EXCEPTIONS = {(7, (1, 3, 5)), (7, (1, 3, 6)), (8, (1, 3, 6)), (9, (1, 4, 7)), (10, (1, 3, 6))}


def canonical(m, H):
    return (m, min(tuple(H), tuple(sorted(m - h for h in H))))


def unit_closure(S):
    m = max(S)
    units = {0, m}
    trace = []
    while True:
        additions = {}
        for rev in (False, True):
            support = {m - i for i in S} if rev else S
            known = {m - i for i in units} if rev else units
            zeros = {u - s for u in known for s in support if u > s}
            for i in sorted(support - known):
                if all(i - s in zeros for s in support if s < i):
                    target = m - i if rev else i
                    additions[target] = rev
        if not additions:
            return units, trace
        for i, rev in sorted(additions.items()):
            trace.append({"coefficient": i, "reversed": rev})
        units.update(additions)


cert = []
exception_count = 0
for m in range(6, 12):
    for H in combinations(range(1, m), 3):
        if any(H[j + 1] == H[j] + 1 for j in (0, 1)):
            continue
        S = set(range(m + 1)) - set(H)
        U, trace = unit_closure(S)
        if U != S:
            assert canonical(m, H) in EXCEPTIONS, (m, H, U)
            exception_count += 1
        cert.append({"degree": m, "holes": H, "unit_trace": trace, "explicit_exception": U != S})

# Independently replay each sequential trace, checking every cited deduction.
for c in cert:
    m = c["degree"]
    S = set(range(m + 1)) - set(c["holes"])
    U = {0, m}
    for step in c["unit_trace"]:
        target = step["coefficient"]
        rev = step["reversed"]
        i = m - target if rev else target
        T = {m - j for j in S} if rev else S
        V = {m - j for j in U} if rev else U
        for j in range(1, i + 1):
            if i - j in T:
                assert any(v >= j and v - j in T for v in V)
        U.add(target)
    if not c["explicit_exception"]:
        assert U == S
    else:
        assert canonical(m, c["holes"]) in EXCEPTIONS
assert len(cert) == 126 and exception_count == 10
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--generate", action="store_true", help="write the trace instead of checking the saved file"
)
path = Path(__file__).with_name("three_isolated_holes_finite_certificate.json")
data = json.dumps(cert, indent=2).encode()
if parser.parse_args().generate:
    path.write_bytes(data)
elif path.read_bytes() != data:
    raise ValueError("Saved trace differs from the replayed certificate")
print(
    "PASS: 126 supports, 116 closed by unit propagation, 10 referred to five written reversal cases."
)
