# Odd-spacing trinomial factors

The October notes study a nonzero polynomial with nonnegative coefficients whose product with $1+ax^b+x^k$ has only zero and one as coefficients, for $0<a<1$ and $0<b<k$. Each argument states its additional restrictions on the gaps.

- [Residue-cycle identities](residue-cycle.md) eliminate the residue classes from a run of unit product coefficients and derive the spacing-three generating functions. The historical discussion mentions a separately supplied four-page spacing-three manuscript. This archive preserves the derivation visible in the chat.
- [Small positive parameters](small-parameters.md) gives an explicit bound depending on the two gaps for odd spacing. Run `python3 odd_b_small_parameter_check.py` to reproduce the supplementary infinitesimal branch checks.
- [Algebraic parameters](algebraic-parameters.md) gives the integrality argument and a negative-binomial truncation obstruction. The [original audit](../algebraic-exception-audit/) has its verifier and results.
- [Norm and reciprocal factors](norm-and-reversal.md) gives the trace restrictions, excludes algebraic degrees through four and totally real parameters, and leaves three possible quintic minimal polynomials in degree five. Run `python3 norm_flip_trace_certificate.py` and compare with [the original output](norm_flip_trace_certificate.json).

The unrestricted elimination for all odd spacings and all algebraic parameters remains open in these notes.
