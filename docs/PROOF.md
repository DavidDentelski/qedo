# A statistical audit of logical block error

20 December 2026 · Exploratory study

## What the bound means

Fix the circuit, channel, distribution of bases, revealed information and loss. Let S be the detectors together with the basis, Y the observable frame, g the reference decision and R its block error probability. A wrong bit anywhere in the frame loses the block. R* is the minimum such error probability over all decisions using S. In a memory with 12 simultaneous observables this is a decision among 4,096 frames. We measure one logical basis per draw.

Write C for the event that a failure enters the audit count. The construction below gives P(C) ≤ R*. For R > 0 the maximal further relative reduction obeys

    H = 1 − R*/R ≤ 1 − P(C)/R = P(uncounted | failure) = q.

An upper limit of 5% means an optimal decoder could remove at most 5% of the reference's remaining block errors, subject to sampling coverage. This compares the population error rates of decision rules. Individual errors have no certified status. A loose upper limit gives no positive lower bound on how much improvement is achievable.

The absolute lower bound on R* transfers across decoders for this observation model. A relative limit belongs to a reference decoder. Changing the channel, code, rounds, logical output, available side information or loss generally requires a fresh audit. The procedure requires a simulator that records the effective fault path. A private benchmark of syndromes and answers alone is insufficient.

## Proof and implementation

At fixed s write p_j = P(S=s,Y=j). Then B(p) = sum p_j − max p_j is the optimal loss contribution. Each of two deterministic GF sweeps retains sets of effective fault paths A_dj, with mass m_dj under the joint DEM. A passive marker tells us whether the sampled path survived. Its value never enters the likelihood, pruning or decoder. The search may be approximate. The retained probability computation must sum genuine retained paths. BP only guides pruning. Every mass used in a ratio has the same normalization on the two sides.

Let a_j = max_d m_dj and b be a maximizer of a. Ignore y = g. For possible error y, use k = g if y = b, else k = b. Allocate a_k to the two sets for y, larger first, up to weight one per set. For the path e the first count probability is the maximum of the two weights multiplied by their respective membership indicators. Its mass is bounded by h = sum_d w_d m_dy ≤ a_k, even with overlap. We subtract small numerical cushions, skip tiny denominators and use the same independent uniform for both stages.

Let alpha = max(0,1 − 10^−7 − h/a_k), using 1 − 10^−7 when a_k and h both vanish. The primary count uses at most (1 − alpha) p_k. Inside a fixed region J, group paths by the full assignment z outside J. For each direction d, let t_d(z) be the retained mass of y in this group and c(z) the larger directional retained mass of k in the same group. The score for this direction is

    1{marked path retained inside J} × c(z) / t_d(z).

Use zero for a vanishing denominator. Summing probability times this score within the group costs at most c(z). Summing over z therefore costs at most p_k. The update adds alpha times the average over two directions and three regions, with a further factor of 1 − 10^−7, and caps the probability at one. The outside assignment only identifies the group. The same region is selected for every path with a given (s,y,k). Scores are nonnegative, so computing them can stop once the previously drawn uniform has been crossed. Skipped additions contribute zero to the reported indicator. Old and grouped counts are nested.

Consequently each final counted mass C_y ≤ min(p_y,p_k). To see sum C_y ≤ B(p), remove a true maximizer j from the list of p values. If j = g all counted terms fit directly. If j = b differs from g, pay C_b from p_g. Otherwise pay C_j from p_b and C_b from p_g if b differs from g. When b = g only C_j needs to be paid from p_g. All remaining terms fit in their own probabilities. This argument uses the actual 12-bit frame, without independent-bit approximations.

In real arithmetic these inequalities are exact. The native implementation uses extended precision and common scaling followed by float64, tiny-mass exclusions and numerical guards. The result is a numerical statistical certificate, with no formal proof of directed rounding. See the [archived frame proof](FRAME_PROOF.md).

## Shared audit settings

The same audit acts on a full, undecomposed Stim detector error model. Duplicate detector and logical signatures are combined by odd parity. The main sweeps use 8,192 states, window 16, guide beta 0.40 and no fast exits. The three region searches use window 18 with the same beta. A deterministic representative for each found frame comes from the same primary search configuration. Two regions start with the symmetric difference of representative supports, the third starts with their union. Add column pairs with the same combined detector and frame signature as one or two starting columns. Include the 480, 1,024 and 320 largest-ranked BP candidates, respectively. The corresponding widths are 16,384, 32,768 and 16,384. Actual sets may be larger. BP uses 16 iterations with incoming-message damping. If either representative is unavailable all three regions use the BP candidates alone.

This common missing-pair convention was standardized during exploration. In the earlier BB72 study a lone witness could seed the region. Three missing-pair BB72 cases with unused capacity were recalculated and all three remained uncounted. The other eligible historical BB72 cases reuse the compatible saved grouped calculations. Earlier Gross primary traces at width 4,096 were replaced by width 8,192 on the same three p = 0.5% failures. The archived color comparison uses the original 8,192-state traces, previously a sensitivity analysis. There is no new leaderboard run. A syndrome with no retained mass is handled conservatively. No sampled marker, true frame, or counting uniform is provided to the decoder.

