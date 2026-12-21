# Testing QEC Audit

## Future confirmation runs

Before drawing any confirmation trials, publish the exact plan or its SHA-256 digest in a public commit. Include the circuits, decoder versions, settings, shot counts, confidence allocation and seed commitments. Keep seeds private until predictions are frozen if the evaluation is blind. Publish the original plan bytes and seeds with the results so readers can verify the earlier commitment.

## Local checks

Start with [installation](docs/INSTALL.md), activate the environment, and run the following commands from the source root.

```bash
python -m pip install pytest build
python -m pytest -q
qec-audit self-test
python results/reproduce.py --check
```

The tests use fixed examples and synthetic protocol fixtures. They need no AWS account or private study data. The [Linux workflow](.github/workflows/tests.yml) also builds and checks the wheel and source distribution.

## Useful feedback

Try the [tutorial](docs/QUICKSTART.md) and a small circuit you can share. Report the OS, CPU architecture, Python and QEC Audit versions, command, expected behavior and observed output. A minimal public Stim example helps reproduce failures.

Keep private paths, credentials, seeds, raw panels and sensitive circuits out of issues. Only the public input directory belongs with an external decoder. Avoid uploading checkpoints and complete terminal logs.

## Changes to scientific behavior

Include deterministic fixtures for frame ordering, nonconvergence, input isolation or statistical behavior affected by the change. Recheck both audit engines. Keep prediction code separate from the evaluator. Version any incompatible checkpoint or reference change. For a release build see [local tooling](tools/README.md).
