# Two gaps in the product polynomial

The October argument uses the [one-gap defect identity](../unfair_dice_one_gap/ONE_GAP_PROOF.md) and its endpoint normalization. A finite family of examples can be checked with [verify.py](verify.py).

The precise statement still to establish is
$$
\boxed{
A,B\in\mathbb R_{\ge0}[x]\text{ monic},\qquad
AB=1+x+\cdots+x^D-x^s-x^t,\quad 0<s<t<D
\ \Longrightarrow\
A,B\in\{0,1\}[x].
}
$$

### What is rigorously available

For $Q=AB^*=\sum_{k=0}^{D}q_kx^k$, the exact identity is
$$
\sum_{k=0}^{D}(q_k-1)^2=2.
$$
Consequently, **two distinct zero coefficients of $Q$ would finish the proof**: those zeros consume the entire sum, forcing every other coefficient of $Q$ to equal one.

Writing $n=\deg B$, endpoint normalization gives
$$
q_n=1+\sum_{i\ge1}a_i b_i.
$$
Once $Q$ is binary, this forces $a_i b_i=0$ for all $i\ge1$, and the coefficient induction makes $A,B$ binary.

Thus a hypothetical counterexample must fall into one of exactly two remaining regimes:
$$
\boxed{
\begin{aligned}
&Q\text{ has exactly one zero, with residual defect energy }1;\\
&Q\text{ has no zeros, with defect energy }2.
\end{aligned}}
$$

**Neither regime has been excluded uniformly for arbitrary $s,t,D$.** The local gap-matching result does not yet guarantee two *distinct* twin zeros, and the proposed collision-energy lemma has not been proved. That is the precise missing step.

There are settled subcases—for example, $s+t=D$, where the product is palindromic and the mirror-prefix saturation argument applies—but they do not cover arbitrary two-gap positions.
