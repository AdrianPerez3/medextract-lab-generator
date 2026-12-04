# Contributing

Start by running the [quickstart](README.md#generate-your-first-reports) and opening a generated page next to its JSON label. The generator, validator and training-data splitter are the main user-facing commands.

## Report a problem

Include the command, seed, Python version and the difference between the expected and actual output. For a layout issue, include the synthetic report ID and page number. For a terminology issue, include the printed name, LOINC code, specimen or method when relevant, and a link to the official term. Use a synthetic fixture that others can share and regenerate.

## Test a change

With the project's Python 3.11 environment active, run the tests from the repository root.

```sh
python -m pip install -r requirements-test.txt
python -m pytest -q
```

On Windows, set `PYTHONUTF8=1` before running the tests, as CI does. Tests that need an optional tool, such as Poppler, skip with a stated reason. [Capabilities and skips](docs/benchmarks/reproducibility.md#capabilities-and-skips)

The tests live beside the modules in `scripts/lib/`. For a rendering or label fix, add a regression case that exercises the printed output and its corresponding target. For a change to bundled terminology, follow the source checks and attribution instructions in [TERMINOLOGY.md](TERMINOLOGY.md).

## Source archives

The [release builder](standalone_release/build_source_release.py) verifies the exact bytes of `reference_ranges.json`, `loinc_metadata.json` and `panel_definitions.json` against the three SHA-256 hashes in `DEMO_SHA256`. A mismatch stops the build. For an intentional change to a public fixture, review its full contents and provenance before updating its matching hash. Use `--data-dir` to run the generator with your own local inputs.

When you add a file that the archive must ship, list it in `SOURCE_FILES` in the builder. When a packaged file changes, rebuild the archive in `dist/` with the pinned official LOINC release and copy the generated `SHA256SUMS` from the archive to the repository root. [Archive build instructions](TERMINOLOGY.md#rebuild-the-demo-archive)

Before you hand an archive on, check it in three ways:

1. **Build it twice.** With the same runtime, both builds print the same SHA-256. Compressed bytes are compared only within one runtime; on another runtime, the release audit compares every member's contents instead.
2. **Audit it.** After copying its `SHA256SUMS` to the repository root, run the inventory and release audits from there. Each exits 0 when its check passes and prints a version-2 receipt; `release` also writes the receipt to `--report`.
3. **Gate it.** Extract the archive into a directory whose path contains a space, and run the platform gate from the extracted root with `--archive`. The gate exits 0 only when every required step passed, and it writes `platform_receipt.json` outside the source.

```sh
python standalone_release/build_source_release.py --loinc-release ../Loinc_2.82 --output dist/first/medextract-lab-generator-source.zip
python standalone_release/build_source_release.py --loinc-release ../Loinc_2.82 --output dist/second/medextract-lab-generator-source.zip
python -B -S scripts/audit_evaluation_artifacts.py inventory --source .
python -B -S scripts/audit_evaluation_artifacts.py release --source . --archive dist/first/medextract-lab-generator-source.zip --report dist/release-receipt.json
```

From the extracted `medextract-lab-generator` directory, use the file form with `-B`:

```sh
python -B scripts/run_platform_gate.py --source . --output "../gate output" --archive /path/to/medextract-lab-generator-source.zip
```

[Gate steps, receipts and platform matrix](docs/benchmarks/reproducibility.md)
