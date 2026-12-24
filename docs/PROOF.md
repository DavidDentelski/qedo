# A statistical audit of logical block error

20 December 2026 · Exploratory study

## Why even the best decoder can fail

In the [three-bit example](../examples/repetition.stim), the detectors report whether neighboring bits disagree. Flipping only the first bit (`100`) and flipping the last two (`011`) both produce detector readings `10`. The correct logical answers are opposite. A decoder that sees only those readings must give the same answer in both cases. Even the best choice loses the probability of the less likely pattern.

The audit looks for this ambiguity without enumerating every fault pattern. It **marks** some failures using a rule whose total probability cannot exceed the best achievable error rate. Since marks occur only on failures, we can bound possible improvement by asking a single question. **Among the decoder's failures, what fraction remains unmarked?** This is a statement about error rates across many shots. An individual mark cannot establish that a particular mistake was unavoidable.

The [glossary](GLOSSARY.md) explains the decoder names and audit terms. The [walkthrough](QUICKSTART.md) shows how the observed counts become a confidence limit.

## What the bound means

Fix the circuit, noise model, distribution of bases, information available to the decoder and loss. We measure one logical basis per draw.

| Symbol | Meaning |
|---|---|
| S | The detector readings and basis supplied to the decoder |
| Y | The true logical frame |
| g(S) | The reference decoder's predicted frame |
| R | The probability that g(S) differs from Y in at least one bit |
| R* | The smallest possible block error probability among all decisions using S |
| C | The event that the audit marks a failure |

With 12 simultaneous observables, the decoder chooses among 4,096 frames. The construction below gives P(C) ≤ R*. For R > 0 the maximal further relative reduction obeys

    H = 1 − R*/R ≤ 1 − P(C)/R = P(unmarked | failure) = q.

For a fixed number of independent shots, condition on the number of failures. In a direct audit the unmarked count then has a binomial distribution with probability q. A one-sided upper confidence limit for q also bounds H. With zero failures the relative bound is unresolved.

An upper limit of 5% means an optimal decoder could remove at most 5% of the reference's remaining block errors, subject to sampling coverage. This compares the population error rates of decision rules. Individual errors have no certified status. A loose upper limit gives no positive lower bound on how much improvement is achievable.

The absolute lower bound on R* transfers across decoders for this observation model. A relative limit belongs to a reference decoder. Changing the channel, code, rounds, logical output, available side information or loss generally requires a fresh audit. The procedure requires a simulator that records the effective fault path. A private benchmark of syndromes and answers alone is insufficient.

## Proof and implementation

### Find competing explanations

At fixed s write p_j = P(S=s,Y=j). Then B(p) = sum p_j − max p_j is the optimal loss contribution. This is the probability left over after choosing the most likely frame for these readings.

The evaluator runs two deterministic Guided Frontier (GF) sweeps. Each retains sets of effective fault paths A_dj, with mass m_dj under the joint detector error model (DEM). A passive marker records whether the sampled path survived the search. Its value never enters the likelihood, pruning or decoder. This intermediate record is distinct from the final decision to mark a failure.

The search may be approximate. The retained probability computation must sum genuine retained paths. Belief propagation (BP) only guides pruning. Every mass used in a ratio has the same normalization on the two sides.

### Allocate probability to failures

Let a_j = max_d m_dj and b be a maximizer of a. Ignore y = g. For possible error y, use k = g if y = b, else k = b. Allocate a_k to the two sets for y, larger first, up to weight one per set. For the path e the first count probability is the maximum of the two weights multiplied by their respective membership indicators. Its mass is bounded by h = sum_d w_d m_dy ≤ a_k, even with overlap. We subtract small numerical cushions, skip tiny denominators and use the same independent uniform for both stages.

Let alpha = max(0,1 − 10^−7 − h/a_k), using 1 − 10^−7 when a_k and h both vanish. The primary count uses at most (1 − alpha) p_k. Inside a fixed region J, group paths by the full assignment z outside J. For each direction d, let t_d(z) be the retained mass of y in this group and c(z) the larger directional retained mass of k in the same group. The score for this direction is

    1{marked path retained inside J} × c(z) / t_d(z).

Use zero for a vanishing denominator. Summing probability times this score within the group costs at most c(z). Summing over z therefore costs at most p_k. The update adds alpha times the average over two directions and three regions, with a further factor of 1 − 10^−7, and caps the probability at one. The outside assignment only identifies the group. The same region is selected for every path with a given (s,y,k). Scores are nonnegative, so computing them can stop once the previously drawn uniform has been crossed. Skipped additions contribute zero to the reported indicator. Old and grouped counts are nested.

Consequently each final counted mass C_y ≤ min(p_y,p_k). To see sum C_y ≤ B(p), remove a true maximizer j from the list of p values. If j = g all counted terms fit directly. If j = b differs from g, pay C_b from p_g. Otherwise pay C_j from p_b and C_b from p_g if b differs from g. When b = g only C_j needs to be paid from p_g. All remaining terms fit in their own probabilities. This argument uses the actual 12-bit frame, without independent-bit approximations.

In real arithmetic these inequalities are exact. The native implementation uses extended precision and common scaling followed by float64, tiny-mass exclusions and numerical guards. The result is a numerical statistical certificate, with no formal proof of directed rounding. See the [archived frame proof](FRAME_PROOF.md).

## Credits and precedents

The search for competing explanations is Guided Frontier ([Leverrier 2026](https://arxiv.org/abs/2612.15295)), which builds on the Frontier decoder ([Leverrier and Urbanke 2026](https://arxiv.org/abs/2606.20513)). Its retained fault patterns keep their exact probabilities, which is what makes the found masses lower bounds. [NOTICE](../NOTICE) lists QEDO's adaptations.

The bound rests on a known principle: when two fault sets produce the same detectors but different logical effects, every decoder fails on at least one of them. [O'Brien, Tarasinski and DiCarlo (2017)](https://arxiv.org/abs/1703.04136) used it for an exact bound on small surface codes. [Cheng, Guo and Pan (2026, Proposition 9.1)](https://arxiv.org/abs/2611.08247) used it for a lower bound on any decoder's failure rate from low-weight fault sets. In classical coding, counting decoding failures in which the decoded word is more likely than the transmitted one gives a lower bound on maximum-likelihood error (Lucas, Bossert and Breitbach, IEEE J. Sel. Areas Commun., 1998; Tal and Vardy, ISIT 2011). The restricted-set bound also has precedent in [Rigby, Olivier and Jarvis](https://arxiv.org/abs/1911.04196). QEDO applies the principle to a fixed decoder's sampled failures, against coset maximum-likelihood decoding, with a one-sided confidence bound.

## Shared audit settings

The same audit acts on a full, undecomposed Stim detector error model. Duplicate detector and logical signatures are combined by odd parity. The main sweeps use 8,192 states, window 16, guide beta 0.40 and no fast exits. The three region searches use window 18 with the same beta. A deterministic representative for each found frame comes from the same primary search configuration. Two regions start with the symmetric difference of representative supports, the third starts with their union. Add column pairs with the same combined detector and frame signature as one or two starting columns. Include the 480, 1,024 and 320 largest-ranked BP candidates, respectively. The corresponding widths are 16,384, 32,768 and 16,384. Actual sets may be larger. BP uses 16 iterations with incoming-message damping. If either representative is unavailable all three regions use the BP candidates alone.

A syndrome with no retained mass is handled conservatively. No sampled marker, true frame, or counting uniform is provided to the decoder.

### Mutually exclusive outcomes

With `exclusive=True` the noise is a set of independent groups, and a path picks one outcome in each group, possibly none. Its probability is the product of those choices, and its detector and logical effects add by XOR. The two sweeps branch once per group. When two partial paths reach the same residual detectors and frame, adding their masses adds disjoint sets of complete paths, even if two outcomes have the same effect. Pruning and tie breaks never look at the sampled path, so the passive tag still records whether that path is in the retained set. Each retained mass is therefore a lower bound on the class probability, and the primary allocation is unchanged.

A regional search takes whole groups: the representatives' groups, every group with a matching signature, and the groups ranked highest by grouped BP (the log odds of no event against any outcome). It fixes every group outside the region to the sampled path's outcome. Given that outside assignment, the groups inside keep their own independent laws, and the outside outcomes add the same offset to the syndrome and to both frames. The regional inequality holds in that slice, and averaging over the outside assignment, which does not depend on the inside, proves it for the region. Splitting one group's outcomes across the boundary would break this step, so it is never done. Slack, the shared uniform and the binomial limit are unchanged.

The following details concern earlier exploratory runs. The [public GF reanalysis](REANALYSIS.md) describes the 29 reported settings and excludes Gross.

The missing-pair convention was standardized during exploration. In the earlier BB72 study a lone witness could seed the region. Three missing-pair BB72 cases with unused capacity were recalculated and all three remained uncounted. The other eligible historical BB72 cases reused the compatible saved grouped calculations. Earlier Gross primary traces at width 4,096 were replaced by width 8,192 on the same three p = 0.5% failures. The archived color comparison used the original 8,192-state traces, previously a sensitivity analysis.

