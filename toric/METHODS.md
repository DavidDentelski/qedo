# Methods and limits

## Problem

Use the periodic d by d checkerboard with data on vertices. Even faces are X checks and odd faces are Z checks. The matrices commute, each sector has rank d²/2 − 1 and the code encodes two qubits. The measured frame consists of the parity of x errors on row zero and column zero followed by the parity of z errors on column zero and row zero. The two pairs of logical representatives have the canonical commutation matrix. A block fails if any of the four frame bits is wrong. Neither decoder observes individual physical errors.

The data channel is independent per vertex with probabilities (57,1,1,1)/60 for I,X,Y,Z, respectively. All syndrome measurements are ideal. Bell references in model.stim implement a classical Pauli-label sampler. Each physical Pauli signature was checked against the direct checkerboard map. The undecomposed Stim model uses three independent effective flips per site, each with probability (1 − sqrt(1 − 4p/3))/2. XOR of their effects has the specified channel. The ground-truth calculation instead sums the four categorical outcomes at each site directly.

## Policies and blindness

UIUF implements [Lin and Lai, Algorithm 2](https://arxiv.org/abs/2506.14745) with synchronous unweighted half-edge growth. Intersect the fully covered edges of the two validation passes in physical-qubit coordinates. Treat these edges as erasures in both final union-find runs. Peeling uses erasures first, then order of edge completion, then row-major index. This is our implementation of that variant. It is not a claim about an author binary, weighted growth, the paper's tie conventions or its single-sector curves. Low-weight tests passed on all 49 cases through weight one at d = 4 and 5,779 through weight two at d = 6.

GF is the supplied joint refined Guided Frontier study implementation, with widths 256, 1,024 and 4,096. The separate passive audit uses width 8,192 with the supplied local group extension. No direction or decoder parameters were fitted. Both policies were applied to the same 50,000 independent physical draws at each distance, with predictions cached for duplicate syndromes. All draws and multiplicities enter the bounds. The path, correct label and independent audit uniform are evaluator inputs only. The two audits share a draw's uniform.

The reference run wrote the d = 4 lock before computing any exact answer. Both d = 4 brackets contained the exact headroom, satisfying the predeclared gate. The d = 6 lock was saved before its exact comparison. The SHA-256 hashes of the lock manifests are

- d = 4 — 1f214b53f82608ee4f690acb60eeab7437947d4b810fc080fb930a067ceb9f8c
- d = 6 — ae63941793d99d92555e554030600914f0eebd3cd835d20495309bf5f0b4f05c

## Blind brackets

For a fixed decoder D, let F be its number of failures and U its number of unmarked failures. QEC-Audit gives P(mark) ≤ R* and marks only failures of D. Consequently H ≤ P(unmarked | D fails). The upper endpoint is the exact binomial upper limit for U out of F. A mark has an aggregate interpretation and does not certify an individual fault as impossible to correct.

The lower endpoint uses a separate argument. Switching to the other fixed decoder is achievable. For D failures fixed by this switch use a lower binomial limit on the fraction of F fixed. For new failures use an upper binomial limit on the number introduced among F plus those introduced, converted to odds. Subtract that upper odds from the lower fixed fraction and clip below at zero. The lower endpoint therefore requires the second decoder. The upper endpoint stands alone.

The family error budget is 0.05 across eight endpoints. Each endpoint receives 0.00625, split equally between the two terms for each lower bound. No independence between decoders or endpoints is needed. The LER intervals in the blind JSON are separate descriptive pointwise intervals. The two paired discordant counts were 809 UIUF-only versus 618 GF-only failures at d = 4 and 499 versus 134 at d = 6. The audit computations use the supplied floating-point safeguards. The statistical guarantees assume correct implementation and the specified noise model.

## Exact optimal risk

The optimal block success probability is the sum over syndromes of the largest of the 16 joint syndrome and label masses. A tie contributes the mass once. Dropping the last, redundant parity in each sector leaves d² − 2 syndrome bits.

At d = 4, start with one unit at the zero signature. At each vertex the new weight at an index equals 57 times its old weight plus the three old weights at the XOR-shifted indices for X, Z and Y. All integers sum to 60^16. Evaluating both fixed decoders on all 16,384 syndromes gives their exact population risks. Repeated predictions agreed with the earlier blind draws.

At d = 6, an explicit table would have 2^38 entries. Split into two groups of three rows. The two sets of single-vertex signatures span binary spaces of dimension 24 each, with a common subspace of dimension 10. Use a basis beginning with this intersection on both sides. Build two tables of 2^24 integer weights by the same four-term recursion. Each half sums to 60^18. The exact joint weight for a given syndrome and label is a dot product over 1,024 compatible pairs of half-table entries, which differ by a known XOR shift on the shared coordinates. Half weights fit in 128 bits and complete weights fit in 256 bits.

For speed the maximum search screens widely separated candidates with positive single-precision sums. Each half weight is scaled by 2^−56. Each product lies between 2^−112 and 2^102, and the sum is below 2^112. Operations are in the normal float range. With rounding to nearest, the relative error bound for at most 1,030 contributing operations along a path is below 0.000062. The ratio of the least possible approximate score of a true winner to the greatest approximate score exceeds 0.99987. Recompute every class within a factor 0.9995 of the largest approximate score using exact integers. Discarded classes therefore cannot win. The integer comparison decides each maximum. Compile with the supplied flags and avoid fast-math.

The noise is invariant under torus translations and dihedral symmetries, including an X/Z exchange when colors swap. For the face-color preserving group, partition first-sector syndromes into orbits. For each first-sector representative sum over all second-sector partners and weight by first-orbit size. A fixed color swap identifies the orbit indices in the two sectors. The total for the pair of orbit indices (i,j) equals that for (j,i). Keep j ≥ i and double the weight when j > i. This only uses invariance of the maximal joint mass. It makes no symmetry assumption about decoder responses.

The d = 6 sum used 76,202,597 weighted representatives covering exactly 2^34 syndromes. The second calculation reproduced all 262,144 integer joint masses and the full optimal numerator at d = 4. An early screen omitted a three-bit-offset permutation, which failed the d = 4 cross-check. The corrected implementation in the archive passed before the d = 6 full sum. A further symmetry check compared every sorted 16-class vector for 24 random syndromes per distance under every translation and dihedral transformation. All 3,072 and 6,912 images matched respectively. The verification checks are empirical software tests.

## Independent d = 6 risk estimates

A deterministic decoder's excess over R* is the sum over syndromes of its lost joint mass relative to the most likely logical class. Exhaustive decoding across all 2^34 syndromes was not attempted. Instead integrate this difference exactly over the 184,633 distinct syndromes reachable by weights zero through three, including all higher-weight contributions producing these syndromes. They account for 89.881947% of the total probability.

For the rest, draw 250,000 fresh independent Pauli errors conditional on weight at least four with seed 816430529. At the sampled syndrome compute the difference of optimal and chosen conditional class probabilities. Set this difference to zero for the 5,816 draws already covered by the exact set. Average these numbers and multiply by the original probability of weight at least four, 0.10367880096. Add the exact contribution and R* to get the decoder LER. No unobserved syndrome is assumed to be decoded correctly.

For a simultaneous 95% verification interval on the two d = 6 risks apply [Maurer and Pontil, Theorem 4](https://arxiv.org/abs/0907.3740) to the bounded difference and its complement, allocating 0.05/4 per direction and decoder. Multiply its radius by the weight-tail probability, intersect with the known range of omitted mass, and map monotonically to H. This check is independent of blind samples. Predictions for overlapping syndromes were verified for consistency. Its confidence family is separate from the original blind family. The GF point estimate is much less informative than its upper endpoint.
