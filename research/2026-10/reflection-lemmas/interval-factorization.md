# Splitting a finite uniform law into independent summands

Christopher D. Long’s solution to Monthly Problem 12531 gives the starting saturation argument. After translating each support by its minimum, all points are integers because one may fix the other die at its minimum. Scaling the two probability polynomials to be monic gives

$$
p(x)q(x)=1+x+\cdots+x^{n-1}=\frac{x^n-1}{x-1},
$$

with $p,q$ monic and having nonnegative real coefficients.  Every root of $p$ or $q$ lies on the unit circle. Since the coefficients are real, the roots of each factor are closed under conjugation, and on the unit circle $\bar\zeta=\zeta^{-1}$. Therefore **$p$ and $q$ are self-reciprocal for every $n$**. The possible real root $-1$ when $n$ is even causes no problem at all. Thus the prime hypothesis used at that point in the published proof is unnecessary.

This gives the following stronger result.

### Complete two-die theorem

Let $X,Y$ be independent, nonconstant finitely supported real random variables, and suppose

$$
X+Y\sim \operatorname{Unif}\{1,\ldots,n\}.
$$

Then, after translating the supports as in the published proof, there are sets

$$
A,B\subseteq\{0,\ldots,n-1\},\qquad 0\in A\cap B,
$$

such that

$$
\boxed{A\oplus B=\{0,1,\ldots,n-1\}},
$$

where $\oplus$ means that every integer has a **unique** representation $a+b$. Moreover,

$$
\boxed{X\text{ is uniform on }A,\qquad Y\text{ is uniform on }B,}
$$

and hence

$$
\boxed{|A|\,|B|=n.}
$$

Conversely, every direct-sum factorization

$$
A\oplus B=[0,n-1]
$$

produces such a pair of dice by putting the uniform distribution on $A$ and $B$.

So the answer “$n$ is composite” is only the first corollary of a full classification theorem.

The proof is almost exactly the published proof, but without assuming primality. Write

$$
p(x)=\sum_{i=0}^a c_i x^i,\qquad
q(x)=\sum_{j=0}^b d_jx^j,
\qquad a\le b.
$$

Self-reciprocity gives

$$
c_0=c_a=d_0=d_b=1.
$$

In fact $a=b$ is impossible: the coefficient of $x^a$ in $pq$ would be at least $c_a+d_a=2$, whereas every coefficient of $1+\cdots+x^{n-1}$ is $1$. Hence $a<b$, so $c_b=0$.

Now examine the coefficient of $x^b$:

$$
1=c_b+d_b+\sum_{i=1}^{b-1}c_i d_{b-i}
  =1+\sum_{i=1}^{b-1}c_i d_{b-i}.
$$

All coefficients are nonnegative, so

$$
c_i d_{b-i}=0.
$$

Since $q$ is reciprocal,

$$
d_{b-i}=d_i,
$$

and therefore

$$
\boxed{c_i d_i=0\qquad(i\ge1).}
$$

The induction already present in the published solution then shows

$$
c_i,d_i\in\{0,1\}.
$$

That part of the argument is exactly what appears near the end of the published proof.  But now it is being applied for arbitrary $n$, rather than merely inside a contradiction for prime $n$.

Let

$$
A=\{i:c_i=1\},\qquad B=\{j:d_j=1\}.
$$

Then

$$
\left(\sum_{a\in A}x^a\right)
\left(\sum_{b\in B}x^b\right)
=\sum_{k=0}^{n-1}x^k
$$

says precisely that each $k\in[0,n-1]$ has one and only one representation $a+b$. Evaluating at $x=1$,

$$
|A||B|=n.
$$

Finally, since $P(x)=p_a p(x)$ and $P(1)=1$,

$$
p_a=\frac1{|A|},
$$

so every occupied face of the first die has probability $1/|A|$; likewise for the second. Thus the editorial observation that each die must be uniform  can be upgraded to the structural direct-sum theorem above.

There are several natural further strengthenings.

1. **Any arithmetic progression.** If $X+Y$ is uniform on
   $$
   \alpha+\delta\{0,\ldots,n-1\},\qquad \delta\ne0,
   $$
   an affine change of variables reduces to the same theorem. Thus both supports themselves lie in the corresponding affine lattice and form a unique additive factorization of that progression.

2. **Any number of dice.** Suppose $X_1,\ldots,X_m$ are independent and nonconstant and
   $$
   X_1+\cdots+X_m\sim U_n.
   $$
   Group $X_i$ against the sum of all the other variables and apply the two-factor theorem. Doing this for every $i$ shows that every $X_i$ is uniform on a finite set $A_i$, and
   $$
   A_1\oplus\cdots\oplus A_m=[0,n-1].
   $$
   Consequently
   $$
   \boxed{n=\prod_{i=1}^m |A_i|.}
   $$
   Conversely every factorization $n=r_1\cdots r_m$, $r_i\ge2$, gives such dice by the usual mixed-radix construction. Hence
   $$
   \boxed{\text{$U_n$ is a convolution of $m$ nondegenerate finite laws}
   \iff \Omega(n)\ge m,}
   $$
   where $\Omega(n)$ counts prime factors with multiplicity. In particular the maximum possible number of nontrivial convolution factors of $U_n$ is exactly $\Omega(n)$.

3. **Convolution-prime formulation.** The original result becomes
   $$
   \boxed{U_n\text{ is indecomposable under nontrivial finite convolution}
   \iff n\text{ is prime}.}
   $$
   More strongly, every convolution factor is itself uniform on a set. This is a much more conceptual probabilistic statement than merely “$n$ must be composite.”

4. **Classify all possible markings.** Once the weights have disappeared, the remaining problem is precisely the classification of direct-sum factorizations
   $$
   A_1\oplus\cdots\oplus A_m=[0,n-1].
   $$
   This belongs to the theory of additive systems and mixed-radix, or “British,” number systems. The known structural theory describes interval factorizations essentially as finite mixed-radix systems followed by contractions.  De Bruijn's broader theorem says additive systems for $\mathbb N_0$ arise as contractions of British number systems.

For the last point, concretely choose integers

$$
g_1,\ldots,g_t\ge2,\qquad n=g_1\cdots g_t,
$$

put $G_0=1,\ G_j=g_1\cdots g_j$, and define the digit sets

$$
D_j=G_{j-1}\{0,1,\ldots,g_j-1\}.
$$

Then

$$
[0,n-1]=D_1\oplus\cdots\oplus D_t.
$$

Partition the digit sets between the dice. For example, for $n=12=2\cdot3\cdot2$,

$$
D_1=\{0,1\},\quad
D_2=\{0,2,4\},\quad
D_3=\{0,6\}.
$$

Taking

$$
A=D_1\oplus D_3=\{0,1,6,7\},\qquad
B=D_2=\{0,2,4\}
$$

gives

$$
A\oplus B=[0,11].
$$

Thus there are valid solutions quite different from the simple construction in the published solution, where one die is consecutive and the other is an arithmetic progression. The latter construction is given in the paper at the outset.
