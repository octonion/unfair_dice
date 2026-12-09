# The spacing-three trinomial

The [original four-page manuscript](b3_trinomial.pdf) proves that for every integer $k\ge1$ with $k\ne3$ and every $0<a<1$, no nonzero polynomial $Q$ with nonnegative real coefficients makes $(1+ax^3+x^k)Q$ a polynomial with all coefficients zero or one. The manuscript and the three programs named in its verification section were recovered from the October “Certify Odd b Cases” chat and its file library. The original author described the note as unrefereed.

For $k=1,2$, for multiples of three, and for $k=4$, use the elementary reductions in Section 2. For $k=5$ the rational interval for $a$ becomes empty at coefficient 46. Sections 3 and 4 handle all remaining exponents by forced recurrences and polynomial sign bounds. In the corollary, first divide any initial power of $x$ out of $g$ so its constant term is positive.

| Original file | Verification |
| --- | --- |
| [verify_b3.py](verify_b3.py) | Checks seven closed-form recurrences, four limiting Sturm inequalities, the finite sign certificates for $k=7,8,10,11$, and the exact sign polynomials for all 32 eligible exponents from 13 through 60. |
| [main_branch_checker.py](main_branch_checker.py) | Uses its own rational Sturm arithmetic and the initial forced zeros. All 20 eligible exponents from 4 through 32 reached an empty interval. |
| [certified_tree.py](certified_tree.py) | Includes the algebraic exceptional points in the full case tree. Every branch died for all 32 eligible exponents from 4 through 50. The five other pairs in Remark 10 also closed. |

The [coefficient indices](depths.tsv) from the two searches agree for all 20 shared exponents. The finite replays supplement the uniform argument in Section 3. The [SHA-256 manifest](SHA256SUMS) identifies the four original files. The copy of the tree checker in the [algebraic-exception audit](../algebraic-exception-audit/) has the same hash.

Run with Python 3 and SymPy from this directory. The main-branch program uses only the standard library.

```sh
sha256sum -c SHA256SUMS
python verify_b3.py
python main_branch_checker.py 4 5 7 8 10 11 13 14 16 17 19 20 22 23 25 26 28 29 31 32
python certified_tree.py 3 4 5 7 8 10 11 13 14 16 17 19 20 22 23 25 26 28 29 31 32 34 35 37 38 40 41 43 44 46 47 49 50
python certified_tree.py 5 7 8 9 11
python certified_tree.py 7 9
```
