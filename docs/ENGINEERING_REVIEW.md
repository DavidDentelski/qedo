# Engineering review · 21 December 2026

## Release decision

Build a local alpha for researchers using Linux x86-64 or WSL. Keep the research checkout, locked outcomes, historical claims and study plans separate. The product measures the benefit still possible for one fixed logical frame decision rule on a specified Stim noise model. It cannot certify arbitrary hardware logs.

## Findings and changes

| Area | Research checkout | Local package design |
|---|---|---|
| Installation | Scorer wheel includes public pilot inputs and private answers. The actual audit requires a second build and changes the working directory. | Compile the patched native engine as a private extension. Include its source and notices. Exclude study data, evaluation seeds, paths and binaries from source control. |
| Scientific integrity | Marker membership, mass accumulation and random counting have separate roles. Several invariants depend on Python assertions. | Fail closed under optimized Python, validate model columns and frame dimensions, use independent random streams, expose a fixed-size one-sided limit. Keep passive membership checks. |
| Performance | Per-shot Python calls, repeated syndromes, duplicate computation of allocation weights and setup per batch. | Keep models in memory, use an isolated public decoder for every syndrome row, price mass once, use the accelerated native path with reference fallback. Verify mark parity before comparing timings. |
| Usability | Generic GF prototype, bespoke scripts, external decoders need manual wiring. | One CLI and Python entry point, batched predictions, frozen input evaluation, explicit public and evaluator files. |
| Reproducibility | Research runner has manifests and checkpointing. Original pilot API assumes an installed data tree. | Record immutable input identities and atomic batches. Require an explicit versioned reference directory and reject legacy artifacts. |
| Portability | Vendor and research code use C++17, SSE4.2, POPCNT and extended precision. | Validate on the available WSL host first. Avoid unsafe fast-math. No native Windows or macOS compatibility claim. |
| Licensing | AGPL-3.0-only audit and Inria Guided Frontier with local adaptations. | Preserve notices, attribution and corresponding source. Confirm authorship, redistribution and release metadata with the maintainers before publication. |

## Release checks

1. Test both public constructors and refuse legacy scorer data.
2. Check exact small-model path mass, labels and counting budgets, including multiple logical observables. Use saved toric inputs for any later public GF timing checks. Reference and accelerated implementations must agree on the validation fixtures.
3. Install from source and from the built wheel in clean environments. Exercise both interfaces, checkpoints, prediction validation, and benchmark privacy boundaries.
4. Report native build requirements and measured end-to-end costs with setup and audit clearly distinguished. Do not infer speedups for other codes.
5. Keep publication, remote infrastructure and additional scientific campaigns outside this local release.

## Research boundary

The underlying proof is a real-arithmetic argument. Floating point guards and exhaustive tests give numerical evidence. Independent review of the proof, native arithmetic, model equivalence and downstream claims is still advisable. Results from a tuned width or decoder on reused inputs are exploratory. A fixed decision rule, independent data and a declared error budget are needed for new confirmation.
