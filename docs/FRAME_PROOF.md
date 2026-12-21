# A simultaneous audit for 12 logical bits

The objective is block error on a memory experiment. The decoder sees S, comprising the memory basis and complete detection event string. It predicts g(S) in {0,…,4095}. The true frame Y is a 12-bit integer. Let R be the probability that g(S) differs from Y, R* the best possible error probability for any decision using S, and H = (R − R*) / R for R > 0. H is the maximum further relative reduction. It is meaningful only for the specified distribution and observations.

## Construction

Fix s, and write p_y = P(S=s,Y=y). The optimal loss at s, as a joint mass, is

    B(p) = sum_y p_y − max_y p_y = min_k sum_{y≠k} p_y.

For each direction j and class y, let A_jy be the set of physical paths retained to the end by the search with that final label. The nonnegative mass m_jy of this set uses the physical Bernoulli probabilities. The lookahead affects which paths survive. It does not provide the probabilities in this calculation. The path sets can depend on s and the known model. They must be defined independent of the marked path.

Define a_y = max_j m_jy and let b be the first maximizing class of a. The elementary bound B(a) ≤ B(p) follows from coordinatewise monotonicity. The restricted-set idea has precedent, including [Rigby, Olivier and Jarvis, Eqs. 44–46](https://arxiv.org/abs/1911.04196). Here is a way to realize and sometimes strengthen that bound on decoder failures alone.

1. Assign cap zero to g. If b differs from g, assign cap a_g to b. Every remaining class has cap a_b.
2. For each class independently allocate this cap to the larger directional set first, with forward breaking ties, then the smaller. If r is the remaining cap, use w_jy = min(1, r/m_jy) for positive masses and subtract w_jy m_jy from r. The code shrinks caps by a factor of 1 − 10⁻⁷ and skips tiny values.
3. For a sampled failure with hidden path e and label y, count it with probability max_j w_jy 1{e ∈ A_jy}. Use an independent uniform draw. This counts identical or overlapping sets conservatively. A marked path is used exclusively for membership after the decoder and weights are fixed.

Let C_y be the resulting counted joint mass for label y. C_g = 0. Each C_y ≤ p_y since the counting probability is at most one. It also satisfies C_y ≤ cap_y because the maximum over weighted memberships is bounded by their sum. The caps and the two bounds prove that sum_y C_y ≤ B(p). To see this for any possible optimal winner k, remove p_k from the right-hand sum.

- If k = g there is no corresponding counted mass.
- If k = b ≠ g, pay C_b from p_g since C_b ≤ a_g ≤ p_g.
- If k ≠ g and b = g, pay C_k from p_g since C_k ≤ a_b ≤ p_g.
- If k, b and g are all distinct, pay C_k from p_b and C_b from p_g.

All other counted classes fit in their own probabilities. There is no double use of a paying class. This argument works for any number of labels. It uses the information in the second direction without treating the two sweeps as independent or summing overlapping probabilities. With just the larger set per class, dropping the numerical cushion, the total counted mass equals B(a). When searches are complete it equals B(p). If only 2 classes are possible, the cap for the alternative class is simply the retained mass of g.

## Sampling uncertainty and limitations

Only failures of the chosen decoder can count. Summing over s gives P(counted) ≤ R* and

    0 ≤ R − R* ≤ P(failure and uncounted)
    0 ≤ H ≤ q = P(uncounted | failure).

Under independent draws with fixed design, for F failures among N draws, U uncounted failures conditional on F follow Binomial(F,q). An exact one-sided 95% upper limit for q, hence also for H, is BetaQuantile(0.95,U+1,F−U) for U<F, otherwise 1. If F=0 the relative result is uninformative. Even a perfect audit requires at least 59 failures to place the pointwise upper limit below 5% and 29 for below 10%. An absolute limit uses N in place of F. The one-sided lower limit for R* uses the count F−U in N. These limits separately have the stated pointwise coverage. For the four primary H values the CSV gives a Bonferroni column at 1−0.05/4 per cell. The other comparisons and the synthetic checks are diagnostic. The two-sided rate intervals are exact binomial intervals.

Neither an individual counted failure nor an uncounted one is evidence that the particular draw must be lost or could be fixed. A missed path can simply reflect pruning, or a coin can fail the fractional test. The procedure certifies a population upper limit subject to the model, sampling and implementation assumptions. It gives no nonzero lower bound on remaining improvement. It cannot be applied to a public list of syndromes and labels alone since it requires path membership. The simulation samples the independent effective error mechanisms in the undecomposed detector model after parity-merging duplicate detector-frame signatures.

Mathematical inequalities assume exact arithmetic. The implementation tracks positive odds in extended precision on x86-64, divides by one common peak before conversion to float64, and stores the logarithm of the common factor including the no-fault probability. The 1/2 basis weight cancels. It compares log masses with GF's native outputs and uses a conservative cushion. This is a numerical statistical certificate, not a formally verified rounding-error proof. Relative mass ratios below 10⁻¹⁸⁰ are ignored for expenditure. Hidden-path membership does not change any retained set.
