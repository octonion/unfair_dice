# Uniform separation for a Boolean block plus one fractional term

Derived in the 7 December 2026 unfair-dice sprint. This is a partial theorem,
not a solution of the unrestricted conjecture. It adapts Baravelli's moving
strip construction to a more general row polynomial and uses a deliberately
coarse, explicit Wiener bound.

## Theorem

Let G(y) be a Boolean polynomial of degree L >= 1 with constant, linear,
and leading coefficients all equal to one. Put q=G(1). Let 0<r<m be integers.
Suppose A(x)=G(x^m)+a x^r with a >= 0, B is monic with nonnegative real coefficients,
and AB is Boolean. Then a is Boolean whenever

    m/r > 4 + 4680 L^2 q^7 + 8 q^8.

In particular, for each fixed such G there is a computable uniform separation
threshold independent of the degree of B. The numerical constant is not
claimed optimal. A separately derived argument now settles the entire range 0<r<m for
G=1+y+y^2; see four_term_unfair_dice_theorem.md.

## Normalization and conjugates

Remove monomial factors. Since A has leading and constant coefficients one,
the corresponding coefficients of B are also one, and all coefficients of
B and A lie in [0,1]. The cases a=0,1 are integral, and division recurrence
then makes B integral and Boolean. Assume 0<a<1.

All roots of A are roots of the monic integral product, so a is an algebraic
integer. Some conjugate lambda has R=|lambda|>1. The division recurrence
makes every b_n an element of Z[a]. Let D be the finite set of their images,
including zero. If b_n>0, the product coefficient at n+r is one, giving

    1-lambda sigma(b_n) = sum_{u in supp G} sigma(b_{n+r-u m}).

For b_n=0, use 1=1+0+...+0. Consequently 1-lambda D is contained in the
q-fold sumset D+...+D. Diameters give R<=q.

## Moving strips and the first two rows

Set b_{i,j}=b_{im+jr}. The cell equation is

    sum_u g_u b_{i-u,j} + a b_{i,j-1} = c_{i,j} in {0,1}.

A positive left entry contributes strictly between zero and one, so the
current column has a positive entry at that row or below. Starting with
b_{0,0}=1 and using b_{i,j+m}=b_{i+r,j} shows every column is occupied.
Let s(j) be its lowest occupied row. Then s(j)<=s(j-1) and
s(j+m)=s(j)-r.

At a drop of depth d, the new d entries have zero left inputs. Integer
triangular recurrence, the constant coefficient g_0=1, and 0<=b<=1 make
them a binary word. The first digit is one. Because g_1=1, its next digit
is zero. Its final digit is zero: otherwise its contribution to the old
bottom, added to the strictly positive left input there, would exceed one.
Thus d>=2. Over an m-column period, total drop depth is r, so a widest
strip has width k>=2m/r.

Use coordinates with a strip starting at column zero, bottom row zero.
Let p_j=b_{0,j}, v_j=b_{1,j}; initially (p_0,v_0)=(1,0). Before the final
drop, negative rows vanish. At the final drop, all their entries are binary.
Their contribution to row zero is a nonnegative integer. The positive
left input a p_{j-1} forces that integer to vanish. Hence

    p_j=1-a p_{j-1}>0.

Row one receives p_j through g_1=1. Its negative-row contribution is again
an integer and must vanish. Therefore

    v_j+p_j+a v_{j-1}=1.

Both identities hold through the final column. After embedding, the first
two column differences satisfy

    Delta_j(y)=(-lambda)^j (1-j y) mod y^2,  1<=j<=k.

Indeed, subtraction gives (1+y)Delta_j=-lambda Delta_{j-1} mod y^2,
and the auxiliary initial difference is one modulo y^2.

## A uniform Wiener bound

On the two-dimensional unit torus let

    F(y,z)=G(y)+lambda z,
    Q_R(y)=G(y)G*(y)-R^2 y^L,
    P_R(y)=Q_R(y)^4,
    K_R=P_R/F,

where G*(y)=y^L G(1/y). Rotating z lets us take lambda=R when estimating
the Wiener norm. On the torus,

    |Q_R| = ||G|^2-R^2| <= (|G|+R)|F| <= 2q |F|.

Thus K_R extends as a C^2 function by zero at the zeros of F. To check
this rigorously, derivatives of order j<=2 off the zero set are
O(|F|^(3-j)), with uniform constants; F is Lipschitz, so the value and
derivative extensions have the required differentiability at each zero.

Use angular derivatives in theta,phi. Uniformly for 1<=R<=q,

    |F|<=2q,   |F_i|<=Lq,    |F_ij|<=L^2 q,
    |Q_i|<=3Lq^2,           |Q_ij|<=5L^2 q^2.

Differentiating K=Q^4/F gives

    |K| <= 128 q^7,
    |K_i| <= 448 L q^7,
    |K_ij| <= 2016 L^2 q^7.

For the last line the six product/quotient-rule contributions have bounds
864, 640, 192, 192, 64, and 64, times L^2 q^7. Consequently

    ||(1-Delta)K||_2 <= 4160 L^2 q^7.

Here torus measure is normalized. The lattice sum obeys

    sum_{n,s in Z} (1+n^2+s^2)^(-2)
      <=1+8 sum_{j>=1} j/(1+j^2)^2 <=5.

The last inequality uses the first summand plus the integral from 1 to
infinity. Weighted Cauchy-Schwarz and Parseval now give

    ||Khat||_1 <= sqrt(5) 4160 L^2 q^7 < 9360 L^2 q^7.

Also ||P_R||_1 <= (q^2+R^2)^4 <=16q^8. Since Q_R(0)=1,
P_R(0)=1 and its linear coefficient p_1 is at most eight. For L>=2,
Q_R's linear coefficient is g_1+g_{L-1}<=2; for L=1 it is 2-R^2.

## Contradiction for wide strips

Column differences obey F*bDelta=cDelta and ||cDelta||_infinity<=1.
Absolute summability permits convolution association, hence

    ||P_R*bDelta||_infinity <9360 L^2 q^7.

At row one of the final column of a strip, the contribution from rows
zero and one is (-lambda)^k(p_1-k). The contribution from negative rows
is a sum of coefficients of P_R against binary digits, so has absolute
value at most 16q^8. If k>8, therefore

    k-8 <= R^k(k-p_1) <9360 L^2 q^7+16q^8.

It follows that every strip has width

    k <8+9360 L^2 q^7+16q^8

unless k<=8, which is harmless. But the widest strip has k>=2m/r.
The stated separation hypothesis is contradictory.

## Scope

This does not cover all one-fractional-coefficient factors, arbitrary
quadrinomials, or the unrestricted conjecture. In particular it needs
the unit linear coefficient of the row polynomial G. The estimate is
deliberately loose; its purpose is a uniform, fully explicit theorem.
