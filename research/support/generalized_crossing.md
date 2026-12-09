# A generalized crossing criterion

Let the two monic nonnegative factors of a Boolean polynomial have integer supports $S,T$. Write $N=|S+T|$ and $M=|S-T|$. Proposition 4 of the [support and energy paper](https://hexagonmath.org/2612.00827v1) uses arithmetic progressions in the difference fibers. The following sufficient condition uses only individual crossings.

**Claim.** For every integer $w$, let $I_w=S\cap(T+w)$. Suppose that for each pair $x<y$ with an element of $I_w$ strictly between them, there is a $z\in S$ with $x<z<y$ and $x+y-w-z\in T$. Then the factorization is fair.

**Proof.** Order representations in each fiber by their $S$ coordinate. Send two difference representations $(x,x-w),(y,y-w)$ to the sum representations $(x,y-w),(y,x-w)$. The common sum is $x+y-w$. The common sum and the ordered endpoints recover $w$, so the map is injective. The witness $z$ supplies a strictly intermediate sum representation. Thus the difference fibers have at most as many nonconsecutive pairs as the sum fibers.

For either operation, if its nonempty fibers have sizes $r$, their total number of nonconsecutive pairs is
$$
\sum_r\binom r2-|S||T|+\#\{\text{nonempty fibers}\},
$$
where the sum is over fibers, counted with multiplicity. The crossing map above, without the intermediate-point requirement, is a bijection between *all* same-fiber pairs for the two operations. The binomial sums agree, hence $M\le N$. The paper’s sumset–difference-set obstruction for an unfair Boolean product requires $M>N$, which proves the claim.

The [recovery checker](verify_generalized_crossing.py) exhausts both supports in a six-element interval and tests the injection and cardinality inequality for every pair satisfying the hypothesis.
