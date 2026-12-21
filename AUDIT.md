# Proof and certificate audit · 7 December 2026

The [README](README.md) lists the results and the command for the local suite. This audit separates the mathematical reductions, the finite data and the external checks. The unrestricted conjecture remains unresolved.

## Recovery

The December support package matched all 33 entries in its original SHA-256 manifest. The arithmetic notes and their three checkers came from separate December exports. Two October proof bundles supplied the exact moment witnesses used in earlier work. The square-positive verifier in the December experiments matched the October copy byte for byte. The experiments now import the shared version. The [support](research/support/SHA256SUMS) and [moment](research/moments/SHA256SUMS) manifests pin all six original data files.

| Original archive | SHA-256 |
| --- | --- |
| `unfair_dice_proofs_and_certificates_2026-12-07.zip` | `156e280f6f1863454d4efe140c0d9562501047f04c75832fb42180245a5bd3d1` |
| `unfair_dice_global_proof_bundle.zip` | `09c40d3c8070f570a9a83340b83bdc644a0ef5562027448a3aeec603552973f7` |
| `unfair_dice_square_positive_proof_bundle.zip` | `305d2f41d82770f818d6ec4d00ad9601e259ee18a18c2bc53cb240ba11455634` |

## Proof audit

### Four terms and longer blocks

The [midpoint proof](research/support/four_term_unfair_dice_theorem.md) uses reversal and the first fractional index to force the midpoint coefficient to be one. A fractional remaining coefficient is an algebraic integer with an expanding conjugate. The diameter argument bounds its modulus by three. Occupancy propagates from the origin, and the period shift covers negative columns even when the spacings share a divisor. At a drop the last two newly exposed entries must vanish. This is what permits the old rows to be used through the endpoint.

The analytic check covers both geometric expansions, the double zeros at the switches, the integration by parts and the summability needed to convolve against bounded arrays. [Exact symbolic calculations](research/support/check_fourier.py) give the energy numerator $55x^3+74x^2+33x+285$ over 4 and the squared norm bound $(4869469/3990)R^6<1225R^6$. The checker also enumerates separated boundary digits. The initial difference needs the correction $(C_0-U)/\lambda$ on new rows. Inherited rows have product digit one and need no correction.

After the analytic and finite exclusions, only width four with preceding drop three can contribute positive width minus depth. Each such occurrence has a predecessor of width at most two, whose deficit cancels it. These pairs are disjoint, contradicting the positive period excess $m-r$.

The [general block statement](research/support/general_boolean_block_separation.md) now explicitly requires $a\ge0$. The original wording omitted this condition needed for positivity. The [geometric block lemma](research/support/gq_forced_rows_lemma.md) forces $3q$ product rows for $q\ge3$. Only the three-term block has the full transition argument here.

### Three holes

The [proof](research/support/three_hole_unfair_dice_theorem.md) uses a unit coefficient to force zeros at all positive differences from earlier supported exponents. Reflection constrains the first and last fractional positions. We checked both orientations, the cuts at runs, the exceptional small cases and the final extraction on the exponent lattice of just one factor. When the middle hole reflects to itself in the two-endpoint case, the support is symmetric. This case is now separated before using a supported reflected hole.

The degree-five support $\{0,2,5\}$ and its reversal use [Ghidelli, Theorem 1.2](https://arxiv.org/abs/2209.09843). The independently checked trinomial formalization below also covers this input.

### Arithmetic and representation counts

- For $Q=AB^*$, the middle coefficient of $QQ^*=CC^*$ gives $\sum q_j^2=C(1)$. Integrality and real conjugates give the totally real obstruction. With complex embeddings the norm and Hölder argument gives the exponent $d+1$ after Jensen. It supplies no upper bound. The Galois argument uses distinct noncyclotomic root blocks and allows multiplicities. The random-polynomial consequence retains the Dedekind-RH assumptions of [Breuillard and Varjú, Theorem 2](https://arxiv.org/abs/1810.13360).
- The [common-value proof](research/arithmetic/coefficient_fields.md) uses the coefficient span, both cubic branches in Appendix A, and the integral multiplication matrix, prefix restrictions and Bessel inequality in Appendices D–G. The quartic proof uses independence of the four nonzero values on the second factor. That step does not extend to the remaining cubic case.
- The [R2 argument](research/arithmetic/two_papers.md) now specifies one class from each factor. Only a **fractional** opposite weight outside the triple gives the companion permutation. A unit paired with a unit fills a sum by itself. The note gives the pigeonhole argument and the minimum-weight exclusion explicitly. Combining the common maximum and triple identities forces a primitive irreducible nonmonic cubic, contradicting integrality. The six-by-six parity argument excludes eight fractional labels under R2. The final six-by-seven profile is a necessary condition only.
- In the [arithmetic compression](research/arithmetic/fixed_size.md), the adjugate argument covers singular templates. Positivity prevents vanishing subsums in the fixed-group application of unit-equation finiteness. Rational weights still escape any fixed prime set at bounded length. Tensor stabilization uses words of length at most $d-1$ to span the field and one further multiplication to force embeddings. It gives no degree-independent height bound.

## Local verification

The [driver](verify_all.py) uses Python 3.13, SymPy 1.14.0, NumPy 2.4.2, Z3 5.5.0.0 and `g++`. It checks the inventories and digests before verification. The support generators run on copies of the programs in an empty temporary directory. All four outputs matched the originals byte for byte. Tests on damaged copies rejected a changed trace and a deleted case in each Fourier file. The driver rejects optimized Python because several original scripts use assertions.

| Fourier stage | Cases | Regions | Result |
| --- | ---: | ---: | --- |
| Widths 7–11 | 90 | 154 intervals | Passed |
| Maximal widths 5 and 6 | 590 | 3,493 rectangles | Passed |
| Width-four transitions | 32 | 145 rectangles | Passed |

The [interval verifier](research/support/audit_g3_certificates.py) reconstructs the filter and exact rational Bernstein coefficients. The [rectangle verifier](research/support/audit_g3_nine_row_certificates.py) independently builds the case sets, squared moduli and direct Bernstein transforms using arbitrary-precision integers. Containment, disjoint interiors and exact area prove coverage because the finite union is closed. See the [detailed audit](research/support/g3_independent_audit.md).

- **Three holes.** Of 126 isolated supports, 116 closed by unit propagation. The other ten match five reversal classes handled in the proof. A separate check covered 30 boundary supports. The [independent prefix test](research/support/check_prefixes.py) gives 154 UNSAT and two SAT results using unrelated forward and reverse cofactor prefixes. Both SAT cases are the degree-five trinomial up to reversal. Prefix feasibility does not imply a full cofactor. This solver cross-check is supplementary.
- **Spectral obstruction.** The [checker](research/support/verify_spectral_obstruction.py) verifies root isolation, positivity, the product and reciprocal identities, irreducibility by incompatible factor degrees modulo 3 and 11, signature $(4,2)$ and the negative coefficient in the underlying factor.
- **Arithmetic.** The checks covered 80 Fibonacci depths, 531 determinant templates, a singular ten-cycle, nine coefficient-field tests and seven addendum tests. The C++ search found two reflected survivors of a support-only filter among 1,846,105 collided R2 patterns through exponent 14. Section 8 of the coefficient-field note rules out both by weights. Symbolic identities and bounded searches support the written case arguments.
- **Moments.** Each October witness passed 1,255 equalities and 52,637 inequalities on 3,424 retained moments. The first has overlap above $9/5$ and fails a linear square. The second has overlap $6/5$. Four kernel vectors and a strictly diagonally dominant positive congruence certify rank 139 in dimension 143. Both stored weighted-square failures were checked. In particular the expectation of $a_1 b_1(a_1-b_1)^2$ is $-204611021303/4398046511104$. The tensor proofs preserve the per-block degree budget, and the circle lift uses separate parity classes. The [reflection tests](research/moments/check_reflection.py) replay 250 seeded rational pairs and the capped and cyclic examples. None of these data is a factorization or a witness for the fully localized relaxation.
- **Minimum coefficient.** The [checker](research/2026-12/minimum-coefficient/verify.py) tests the carry-free tensor identities exactly on 39 cases and the palindromic overlap identity symbolically. It replays the Nguyen Xuan–Pham–Pham family numerically at 60 digits for eight values of $n$ up to 100. That replay is a calibration only.
- **Galois orbits.** The [checker](research/2026-12/galois-orbits/verify.py) verifies the norm identities $N(A_P)=P$ and $N(B_P)=P^2$ by resultants, the energy identities on three random complex factorizations, the degree-three inequality example, and the cubic relaxation example exactly in $\mathbb Q(\beta)$. The PARI scan `scan.py` is exploratory, needs `cypari2` and is not run by the driver.

## Separate external replays

These are independent runs of the cited authors' packages. The local driver needs no network access once its dependencies are installed. It does not download or run third-party proof archives.

### Eight-label exclusion

For [twinheterodox, 2612.00708v1](https://hexagonmath.org/2612.00708v1), the [archived release](https://github.com/twinheterodox/combinatorics-and-probability/releases/download/letac-v1.0.0/letac-proofs-v1.zip) passed the standalone checker with **625 valid proofs and zero holes**. The [source package](https://hexagonmath.org/src/2612.00708v1) also regenerated all 625 claims and checked them internally. The two algebraic enumerations reproduced in both runs.

| Split | Geometry | Weight |
| --- | ---: | ---: |
| 2 + 4 | 1 | 109 |
| 3 + 3 | 1 | 62 |
| 2 + 5 | 42 | 41 |
| 3 + 4 | 1 | 368 |

The 1 + 6 enumeration covered 2,401 labelled graphs, 4,966 graph/polynomial pairs and 348 subset survivors, all forcing a unit interior weight. The 1 + 7 enumeration covered 6,874 classes representing 759,375 labelled graphs. The 115 nonsingular and 19 singular assignments with nonconstant interiors led to 185 endpoint choices, all excluded. The additional large 2 + 5 run verified position coverage and 1,306 weight contradictions.

Use Python with `python-flint==0.9.0`, Java (tested with 25), and [SMTInterpol 2.5-1388-ga5a4ab0c](https://repo.maven.apache.org/maven2/de/uni-freiburg/informatik/ultimate/smtinterpol/2.5-1388-ga5a4ab0c/smtinterpol-2.5-1388-ga5a4ab0c.jar). Extract the release at the working directory and each Hexagon source ZIP in a directory named for its version. Save the jar as `smt.jar`.

```sh
python checks/verify.py --jar smt.jar
python 2612.00708v1/anc/recheck.py --jar smt.jar --jobs 4
python checks/verify.py --case 2-5-large --jar smt.jar --jobs 6
python 2612.00755v1/anc/checks/verify.py
```

The last command checks [twinheterodox, 2612.00755v1](https://hexagonmath.org/2612.00755v1) using its [source package](https://hexagonmath.org/src/2612.00755v1). All four checks passed, covering the norm discrepancy, predecessor lists, complementary pairs and polynomial elimination.

### Trinomial input

[Baravelli v2](https://hexagonmath.org/2611.00674v2) matched the manuscript in the [pinned proof repository](https://github.com/esonde/unfair-polynomials-conjecture/tree/7241a53bed334df9cf8ef635d51e32ae29706a9e/lean/v2). From that checkout with Elan installed, run

```sh
cd lean/v2
lake exe cache get
lake build
lake comparator --config comparator.json
lake env lean --stdin <<'LEAN'
import Solution
#print axioms UnfairTrinomial.trinomial_factor
#print axioms UnfairTrinomial.uniform_of_independent_random_variables
#print axioms Trinomial.Fourier.fourier_bound
LEAN
```

The Lean 4.35.0-rc2 default kernel accepted the solution against both challenge declarations. The three axiom reports contained only `propext`, `Classical.choice` and `Quot.sound`. This check covers the external theorem and its probability formulation. It does not formalize the December extensions.

### External SHA-256 pins

The source ZIP contents also matched the per-file hashes in the three versioned Hexagon source trees.

```text
7ec7fcc90511affb4c665a232a3ca20e4cb298a5a722c379af044bb250347887  2611.00674v2.src
42cff151d4133858cb8509ac3b0f084ad280c6800e9a56060bd8b40065d184e0  2612.00708v1.src
d961a91c2491ed86bc8905665eddd76a42419f050731be9d2b3f08769b0f47fe  2612.00755v1.src
44df4716633c3700cc39454aa1b5898f9111b9428c08bff9a2beb350a07ca549  letac-proofs-v1.zip
5f3277cb94546e0305a6bb1c29752f5ad30857f08bc6d82c6ba60798d1f869f4  smt.jar
```
