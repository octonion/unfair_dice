# Permutation-fair dice

Each die has equiprobable labeled faces. The labels across different dice are disjoint, and every ordering of one roll per die occurs with equal probability. The [October proofs](bounds.md) derive face-count divisibility bounds for full and partial fairness, a limitation of that arithmetic method and an obstruction for one insertion construction. These arguments address orderings of the rolls. The unfair-dice conjecture elsewhere in this repository concerns the distribution of their sum.

The quadrature estimates depend on the endpoint, positivity and node-separation bounds in the paper. The Bessel-constant refinement is a working asymptotic derivation and has not been independently verified here. Finite checks below cover the separate factorial-divisibility and moment arguments. [Gavenčiak, Haeupler and Rozhoň, *General Constructions of Permutation-Fair Dice*](https://arxiv.org/abs/2610.15421)

In the partial-fairness argument, summing over extensions to a fixed larger symbol set counts each short occurrence once for every choice of one position of each additional symbol. This multiplicity is the product of their positive counts and is independent of the ordering of the original symbols.

Run `python3 verify.py` to enumerate every subset of the constructed face-count vectors through 12 dice and check the squared-node quadrature obstruction using exact integrals.
