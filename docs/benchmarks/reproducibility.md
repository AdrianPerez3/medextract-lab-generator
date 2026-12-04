# Reproducibility and platform support

This page says how each platform is gated, how to run the same gate, and what its receipts record. It also states
which output bytes are expected to match across platforms, and which match only within one runtime.

## Platform matrix

Each platform runs the same gate on one candidate. The candidate is identified by its ledger digest,
`candidate.inventory_sha256`, which is the SHA-256 of `SHA256SUMS`. Every run uses Python 3.11. The receipts are not
part of the source: writing them into it would change the ledger they name.

| Platform | How it is gated | Candidate | Where the receipt lives |
| --- | --- | --- | --- |
| macOS arm64 | Locally, Python 3.11.9, with Poppler | The source archive, extracted into a path with a space, with `--archive` | With the release records, outside the source tree |
| Linux arm64 | Locally in Docker `python:3.11-trixie` (Debian trixie, not Ubuntu), native arm64, with `poppler-utils` | The extracted source archive, with `--archive` | With the release records, outside the source tree |
| Linux x86-64 | The same image as amd64, under emulation | The extracted source archive, with `--archive` | With the release records, outside the source tree |
| Windows | Hosted: job `windows` of `.github/workflows/test.yml` on `windows-latest`, without Poppler | The checkout | Workflow artifact `platform-receipt-windows-<sha>-attempt-<n>` (kept 14 days), then with the release records |
| Ubuntu and macOS, hosted | Hosted: jobs `linux` (`ubuntu-latest`) and `macos` (`macos-latest`), with Poppler | The checkout | Workflow artifacts `platform-receipt-linux-<sha>-attempt-<n>` and `platform-receipt-macos-<sha>-attempt-<n>` (kept 14 days), then with the release records |

The release records are named in the release notes of the version they belong to.

- The Docker image is pinned by its index digest,
  `sha256:1829edfddfa93b381f575e89221003055b9a0b6cf03dfe786edd798bb6817e83`.
- Windows and the hosted Ubuntu and macOS runners are pending a hosted run.
- The in-process Windows-newline simulation (`scripts/lib/newline_simulation.py`, used by
  `scripts/lib/test_newline_portability.py`) runs on every platform. It does not qualify Windows.
- Hosted runs gate the checkout, not an archive. Building the archive needs the licensed LOINC release, which is not
  distributed, so their `release-audit` step is recorded as not run.

### Hosted receipts as evidence

A hosted receipt counts as qualification evidence only under these rules:

- **The run was started by `push` or `workflow_dispatch`.** A `pull_request` run gates the pull request's merge
  commit, not the candidate.
- **The artifact is the receipt of that run.** Each job uploads `platform_receipt.json` and `logs/` as
  `platform-receipt-<os>-<commit sha>-attempt-<n>`, kept for 14 days. Only `platform_receipt.json` goes to the
  release records: the logs are raw and not redacted (see [Run the gate](#run-the-gate)).
- **Whoever downloads it records** the run ID, the head SHA and the runner image version from the job log. The
  receipt itself names no commit.
- **A Linux or macOS receipt qualifies only if Poppler was available and its audit passed.** The `linux` and `macos`
  jobs install Poppler and then fail unless the receipt shows `capabilities.poppler` available and the
  `v3-multipage-poppler-audit` step passed. The hosted `ubuntu-latest` runner installs whatever Poppler its apt
  archive carries, which may differ from the Poppler 25.x builds the audit was validated with. The version is
  recorded in `capabilities.poppler`, so read a first failure of the `linux` job's Poppler audit as a version
  question before a product defect.
- **A Windows receipt qualifies only if symlinks were available and no test skipped for lack of symlink privilege.**
  The `windows` job fails unless the receipt shows `capabilities.symlinks` true and no key of `suite.skip_reasons`
  contains "Creating symlinks needs privilege".

The job timeout is 75 minutes, which is longer than the gate's 3,600 s suite timeout, so a hung suite is stopped by
the gate and still leaves a receipt. A job uploads its receipt whenever the gate started, including when it failed.

The separate workflow `.github/workflows/benchmark-verification.yml` holds the optional replay of the public
punctuation benchmark. It runs only on a manual dispatch with its `external_punctuation` input ticked, because it
downloads a public asset. It is not part of any platform receipt.

## Run the gate

Install `requirements-test.txt` (the pinned packages plus pytest) into a Python 3.11 environment. Then, from the root
of a checkout or of an extracted source archive:

```sh
python -B scripts/run_platform_gate.py --source . --output "../gate output"
```

To gate an extracted archive, also name the ZIP it came from. The gate then audits that ZIP against the tree:

```sh
python -B scripts/run_platform_gate.py --source . --output "../gate output" --archive /path/to/medextract-lab-generator-source.zip
```

- **Run the file with `-B`**, or with `PYTHONDONTWRITEBYTECODE` set. Otherwise the gate refuses to start, because
  Python would write bytecode into the source before the gate's snapshot.
- **`--output`** must be outside the source. It can be new, empty, or a previous gate output, whose receipt and logs
  are replaced.
- **The gate never writes inside the source.** Its steps write into a temporary scratch directory whose path
  contains a space. That directory is removed at the end.
- **`--no-suite`** skips the full test suite. The receipt's `scope` then says that the suite was not run.
- **Exit status:** 0 when the receipt passed, 1 when it did not, and 2 on a usage or environment error. With exit 2
  no receipt is written.
- **Output:** `platform_receipt.json`, plus `logs/<step>.out` and `logs/<step>.err` with each step's stdout and
  stderr. The logs hold the children's raw output and are not redacted, so they can name paths on the machine that
  ran the gate. Only `platform_receipt.json` is portable and safe to file with the release records.

The gate uses only the Python standard library and makes no network access. Each step runs as a child of the same
interpreter with `-B`, from the source root. The steps that need only the standard library also run with `-E -S`,
which ignores `PYTHON*` environment variables and site-packages.

### Steps

The steps run in this order.

| Step | What it checks | Required |
| --- | --- | --- |
| `inventory` | `audit_evaluation_artifacts.py inventory`: the ledger lists exactly the allowlisted files, with their SHA-256. | Yes |
| `release-audit` | `audit_evaluation_artifacts.py release` of the `--archive` ZIP against the tree. | Yes with `--archive`; otherwise recorded as not run |
| `baseline-<id>` | Each score replay bundled in `docs/benchmarks/baselines-v1.json` (`row-association-example-v1`, `paired-photocopy-v1`) passes. External and regenerated baselines are recorded as unavailable. | Yes, for the bundled replays |
| `lab-row-score` | The lab-row replay writes a `score.json` equal, byte for byte, to `examples/lab-row-scoring/score.json`. | Yes |
| `readme-extract`, `readme-score-extracted`, `readme-score-swapped` | The README's "Extract rows from a page image" commands give the outcomes pinned in the gate. The swapped control scores fewer associations. | Yes |
| `quickstart-generate`, `quickstart-validate` | The quickstart commands are read from the README and run. The validator's counts must equal the README's sentence about reports, page images, result rows and codes. | Yes |
| `quickstart-v2-digest` | The regenerated `reports.jsonl` digest against the registry's `quickstart-v2`: whether it was `reproduced`, `runtime_match`, and the recorded and observed data revisions. | Informational: never fails the gate |
| `v3-multipage-generate`, `v3-multipage-validate` | A three-report schema-v3 run in which one report spans two pages validates with `--verify-source`. | Yes |
| `v3-multipage-poppler-audit` | The independent Poppler audit of that run. | Optional: unavailable without Poppler |
| `help-<script>` | Each command-line entry point listed in the ledger exits 0 from `--help` and prints a `usage:` line. An entry point is a top-level script with an `if __name__ == "__main__":` guard. A listed script without one is a library module, recorded as `library-<script>` and not run. | Yes |
| `suite` | `python -B -m pytest -p no:cacheprovider -c <config> --rootdir . --confcutdir . -q`, with a JUnit report and a temporary directory in scratch: no failure, no error, at least one pass. | Yes, unless `--no-suite` |
| `inventory-final`, `tree-unchanged` | The inventory again. Then every entry under the source, except a top-level `.git`, has the same kind, mode, size, modification time and link target as before the first step. | Yes |

For the `suite` step, `<config>` is the candidate's own pytest configuration file if it has one, and otherwise an
empty one in scratch, so no configuration above the source root applies. `PYTEST_ADDOPTS`, `PYTEST_PLUGINS` and
`PYTHONSAFEPATH` are removed from the suite's environment. The step's `details` record names only, never values:

- `config`: the configuration used;
- `environment_removed`: the variables removed;
- `python_variables`: the `PYTHON*` variables the suite still inherits, such as the gate's own
  `PYTHONDONTWRITEBYTECODE`;
- `pytest11_plugins`: the `pytest11` entry-point plugins the suite's interpreter sees, which pytest loads unless
  plugin autoloading is disabled. A child started as the suite is (from the source root, with the suite's
  environment) reads them, and the field is `null` if that child could not run.

**The pass rule.** A receipt passes only when every required step ran and passed, no step that ran failed, and the
suite passed (unless `--no-suite` was given). An optional step may be unavailable, for example when a tool is
missing, and is then recorded with its reason. An optional step that ran and failed fails the gate. A step whose
prerequisite failed is recorded as not run, with that reason.

## Read `platform_receipt.json`

| Field | What it records |
| --- | --- |
| `platform_receipt_schema_version`, `passed`, `scope` | The receipt version; the result; and a sentence stating what the run covers and what it does not claim. The sentence names the candidate's kind, whether the suite ran, whether the release audit ran and whether the Poppler audit ran. |
| `candidate` | What was gated: `kind` (`checkout` when the root has a `.git` entry, otherwise `extracted-archive`), `inventory_sha256`, the payload count and the archive digest when `--archive` was given. |
| `interpreter` | The Python implementation and version, the executable's file name (`executable_name`), and its UTF-8 mode as the `-B` steps see it (`utf8_mode`) and as the `-E -S` steps see it (`utf8_mode_isolated`). |
| `platform` | The operating system, release and machine, and `platform.platform()`. |
| `packages`, `package_probe` | The installed versions of the runtime and test packages, and the PDFium build, read by a child of the same interpreter. A missing package is `null`. `package_probe` says whether that child ran, or why not. |
| `capabilities` | `poppler`, `tesseract` and `loinc_release`, each `{"available": true, "version"}` or `{"available": false, "reason"}`; and three booleans, `case_insensitive_fs`, `symlinks` and `path_with_space`. |
| `steps` | One record per step: name, whether it is required, `status`, the argument list as run, exit status, duration, `stdout_sha256`, `stdout_sha256_lf`, the tail of stderr, the reason for a failure or skip, and step-specific `details`. |
| `suite` | Test counts, and `skip_reasons`: every skip reason with its count. |
| `counts` | The number of steps, required steps, passes and failures. |

- A step's `status` is `passed`, `failed`, `not run`, `unavailable` or `informational`. Its `passed` is `true` for
  a pass, `false` for a failure or a required step that did not pass, and otherwise `null`.
- **Recorded arguments are portable.** In each step's argument list, the interpreter is written as `python`, the
  archive by its file name, and scratch paths as `<scratch>/…`.
- **Machine paths are replaced in the whole receipt**, in stderr tails, reasons and details too. The prefixes
  replaced are the source (`<root>`), the scratch directory (`<scratch>`), the output (`<output>`), the interpreter's
  directory and prefixes (`<python>`), the temporary directory (`<tmp>`) and the home directory when one can be
  found (`<home>`). An absolute path under none of these prefixes is kept as it was printed.
- **`stdout_sha256` hashes the bytes the step printed, and `stdout_sha256_lf` the same bytes after CRLF is converted
  to LF.** For steps whose stdout follows the platform's newline convention (see the newline policy below), the first
  digest differs on Windows. Compare those steps by `stdout_sha256_lf`, or as parsed JSON.
- **The receipt names no commit.** It binds the candidate through `candidate.inventory_sha256`.

## Release audit and receipt v2

Run both commands from the source root:

```sh
python -B -S scripts/audit_evaluation_artifacts.py inventory --source .
python -B -S scripts/audit_evaluation_artifacts.py release --source . --archive source.zip --report release-receipt.json
```

`inventory` checks that `SHA256SUMS` lists exactly the files that the reviewed builder allowlists, and that each file
has its listed SHA-256. `release` also checks the ZIP: its member names, file types, sizes and contents, against that
ledger. Both print the receipt as LF UTF-8 JSON, and `release` also writes it to `--report`. Both exit 0 on success
and 2 on a failure, with the reason on stderr.

The receipt has `release_receipt_schema_version: 2`. Besides the ledger, builder, allowlist and licensed-catalog
digests, it records:

- **`source.git`**: `{"commit", "tree", "clean"}` for the checkout's HEAD, or `{"available": false, "reason"}`.
  - It is recorded only when the audited source is the directory that holds the audit's own code, which is the
    documented `--source .` flow, and that directory has its own `.git`. Git is told never to look above it
    (`GIT_CEILING_DIRECTORIES`). For any other source, the receipt gives the reason, and no git command runs at all.
  - It needs git 2.44 or later on `PATH`. Older git rejects one of the read-only options, and the identity is then
    unavailable.
  - Git runs read-only: no optional index refresh, no replace references, no lazy fetch and no file-system monitor.
    Inherited `GIT_*` variables are dropped, the source must be the top level of its work tree, and submodules are
    not entered.
  - If a content filter comes from any configuration other than the machine's system or global configuration, the
    audit does not run `git status` and records no identity. Repositories that define their own filter, such as
    git-crypt or a local Git LFS install, are in this case.
  - `clean` covers tracked files only. An untracked new file leaves it `true`.
  - An extracted archive has no `.git`, so it records no identity.
  - A git failure never fails the audit. It becomes the reason.
- **`runtime`**: the Python implementation and version, the operating system, release and machine, and
  `sys.platform`.
- **`signoffs: []`** and **`publication: {"state": "unpublished", "evidence": null}`**, always. An audit is neither a
  sign-off nor a publication, so the receipt never records either.
- **`archive`** (release mode only): the ZIP's SHA-256, its ledger digest, its root folder and its member count.

**`source.git` is a claim made by the checkout, not a binding.** It names the checkout's HEAD, and the audited files
need not equal HEAD's tree: changed tracked files give `clean: false`, and new untracked files are not seen at all.
What binds a receipt to its candidate is `source.inventory_sha256`, the digest of the ledger that lists every
payload's SHA-256.

## Newline policy

The published commit `cedb3969` is the reference.

- **Formats added after `cedb3969` are written with LF on every platform.** They include the schema-v3 labels,
  coordinate sidecars, `reports.jsonl`, `coverage_report.json` and `metadata.json`; `pdf_headings.jsonl`; the
  routine terminology pack and other compiled terminology packs; capture bundles, projections and scoring packages;
  v3 split plans and training packages; and cohort, cohort-audit and benchmark receipts. Their bytes, and the
  identifiers derived from them, do not depend on the platform's newline convention.
- **JSON receipts of these formats printed to stdout are LF UTF-8 bytes.** That covers
  `validate_synthetic_dataset.py --json-receipt`, `validate_capture_views.py --json-receipt` and every receipt of
  `audit_evaluation_artifacts.py`.
- **Routes published at `cedb3969` keep native newlines**, CRLF on Windows, as they always have. They are written in
  text mode:
  - the schema-v2 visible and normalized labels and coordinate sidecars;
  - a v2 run's `reports.jsonl`, `coverage_report.json` and `metadata.json`;
  - the SFT, DPO and GRPO JSONL files, and the files of the v2 packager (`package_training_data.py` without
    `--evaluation-splits`): the split JSONL files, `report_splits.json` and `packaging_report.json`;
  - `validation_report.json` from `validate_synthetic_dataset.py`;
  - the coordinate files, `reports.jsonl` and `pairing.json` from `make_paired_views.py`, and the JSON files and
    `reports.jsonl` of `generate_paired_ocr_challenge.py`;
  - the HTML report of `analyze_synthetic_dataset.py --html`.

  A Windows v2 label equals the POSIX label after CRLF is converted to LF. Files that record a label's SHA-256
  (`reports.jsonl`, and `ground_truth_sha256` in a coordinate sidecar) hash the bytes actually written, so on Windows
  those digests differ from POSIX.
- **Published commands that print JSON through text-mode stdout** give CRLF on Windows. These are the frozen scorers
  `score_row_associations.py`, `score_ocr_benchmark.py` and `score_paired_ocr.py`, and also `extract_ocr_rows.py`,
  `generate_paired_ocr_challenge.py`, the default summary of `validate_synthetic_dataset.py` and the JSON summary of
  `analyze_synthetic_dataset.py`. Compare their output as parsed JSON. `score_lab_rows.py` writes LF bytes.
- **A schema-v3 `metadata.json` records the full Python version string and the reportlab and numpy versions.** It
  therefore differs between interpreter builds; compare it field by field. The v3 labels hold no runtime versions.
- **A v3 `reports.jsonl` records the SHA-256 of each report's PDF, labels and coordinate sidecar.** It and the
  identifiers derived from it (the source report group ID, the view IDs and the scoring manifests) are equal wherever
  those files are equal. PDF page streams are Flate-compressed (see below). The suite pins v3 PDF, label and
  coordinate digests, so the gate's `suite` step checks them on each gated platform.

The Windows statements above come from the code and from the in-process simulation. Real Windows bytes are pending
the hosted run.

## Same-runtime byte claims

Some bytes are claimed equal only within one runtime: the same platform, Python build and library versions.

- **Compressed ZIP bytes.** Two builds of the source archive with one runtime give the same SHA-256. Another runtime
  may compress differently. Across runtimes, the claim is that every member's contents are equal, which the release
  audit checks member by member against the ledger.
- **Raster bytes.** Page images and capture rasters are claimed equal only within one runtime. Strict raster replay
  (`--verify-raster`) on another runtime reports the check as `unavailable`, with the reason
  `runtime_mismatch:<key>`. No cross-runtime raster claim is made.
- **PDF bytes.** ReportLab compresses page streams with zlib, as the ZIP is compressed. The PDF digests pinned in the
  suite are checked on each gated platform, and no further cross-runtime claim is made.
- **The `quickstart-v2` digest.** The gate records it as informational, with `runtime_match` and the recorded and
  observed data revisions.

## Capabilities and skips

The gate records each capability in `capabilities` (see the receipt fields above). The suite skips a test only with a
declared reason, and the receipt groups those reasons in `suite.skip_reasons`.

| Capability | Needed for | Without it |
| --- | --- | --- |
| Poppler (`pdfinfo`, `pdftotext`) | The independent PDF audit: the gate's `v3-multipage-poppler-audit` step and the independent PDF audit tests | The step is unavailable, and those tests skip with a reason that names Poppler. |
| Tesseract | Fresh OCR of page images (`--image`, `run_ocr_evaluation.py fresh`) | Saved-TSV replay still works. The gate records the version and runs no recognition. |
| LOINC 2.82 release (licensed) | Rebuilding the source archive, the routine pack or a custom vocabulary | Everything else. The gate records it as unavailable, because it is not a gate input. |
| Symlink creation | Tests that create symlinks | Those tests skip where creating a symlink fails (see the Windows notes below). |
| Case-insensitive file system | Three controls that check case-variant paths | They skip on a case-sensitive file system. |

The gate treats the PDF tools as Poppler only when both `pdfinfo -v` and `pdftotext -v` name Poppler. On the hosted
Windows runner, a `pdftotext` may be on `PATH` without `pdfinfo`. That receipt records Poppler as unavailable.

Other declared skips:

- the camera-v1 projection digest, which skips when the capture runtime, for example the Python version, differs
  from the one that recorded it;
- the opt-in E3b evidence test, which needs `MEDEXTRACT_E3B_EVIDENCE`;
- the release-audit tests that use a real git, when git is missing or older than 2.44, and on Windows those whose
  fixtures are POSIX shell programs;
- the test of the audit's own Git identity, in a source without its own `.git` (an extracted archive) or in a
  checkout that defines its own content filter;
- on Windows, tests of POSIX-only features: `os.wait4`, named pipes and FIFOs, POSIX file modes and process groups;
- two split-verifier tests that skip if `pypdfium2` is not installed. `requirements.txt` installs it.

## Windows notes

These follow from the code. None of them has been run on Windows yet.

- **Sharded rendering and shard merging refuse on Windows** until their platform qualification (R4.3) is done.
  `render_synthetic_shard.py` and `merge_synthetic_shards.py` exit 2 before reading or creating anything. Planning
  and one-shot runs without shards are not refused. The shard tests skip on Windows with the refusal message as their
  reason.
- **The shard lock.** On POSIX a writer holds a kernel advisory lock (`fcntl.flock`). The operating system releases
  it when the writer exits, so a resuming writer takes over without checking process IDs, and no other process is
  ever signalled. A Python without `fcntl` refuses sharded rendering.
- **Symlinks.** Tests that create symlinks through `symlink_or_skip` skip, with the reason "Creating symlinks needs
  privilege on this platform", only on Windows and only when creating the link fails. A Windows user without
  administrator rights or Developer Mode sees these skips. On POSIX these tests always run. One older test of the
  ground-truth writer skips with "Creating symlinks is unavailable" on any platform where creating the link fails.
  The gate records `capabilities.symlinks`, and the hosted `windows` job requires it (see
  [Hosted receipts as evidence](#hosted-receipts-as-evidence)).
- **UTF-8 mode.** Both workflows set `PYTHONUTF8=1`, so the suite and the `-B` steps run in UTF-8 mode there; run
  the suite on Windows the same way. The `-E -S` steps ignore `PYTHONUTF8` and run in the platform's default mode.
  The receipt records both modes, `interpreter.utf8_mode` and `interpreter.utf8_mode_isolated`.
- **Newlines.** See the [newline policy](#newline-policy). The repository's `.gitattributes` checks text files out
  with LF on every platform.
- **Timeouts.** When a step times out, the gate stops the step's whole process group on POSIX. On Windows it stops
  only the step's own process.

## Compatibility with `cedb3969`

- **The command-line contract is pinned.** `scripts/lib/fixtures/legacy_cli_cedb3969.json` (fixture schema 3) was
  read from the argument parsers of the 11 entry points published at `cedb3969`, including the source builder. It
  holds 80 entries: 76 option strings (54 besides `-h` and `--help`) and 4 positional arguments. For each entry it
  records `dest`, the default, the choices, the required flag, `nargs`, the action, `type`, `const` and any mutually
  exclusive group. The test `test_legacy_cli_help_defaults_and_frozen_outputs_match`
  checks that each option still exists, unchanged except that its choices may grow. It also runs every entry point's
  `--help`, and replays the frozen outputs that do not depend on the runtime: the lab-row golden `score.json`,
  `row-association-example-v1` and `paired-photocopy-v1`.
- **Four options resolve their published defaults after parsing.** They are the generator's `--european` and
  `--name-style`, and the packager's `--split` and `--seed`. Their parser default is now `None`, so that an explicitly
  passed option can be detected, and the published value is filled in after parsing. The test allows exactly these
  four. It checks that the published v2 route writes the same files, byte for byte apart from the wall-clock fields,
  whether or not the published value is passed explicitly. A program that reads a parser's defaults directly sees
  `None` for them.
- **Schema-v3 routes require an explicit opt-in.** Without `--schema-version 3`, the generator refuses every v3
  option, and the v2-only tools refuse v3 inputs. Each refusal is a one-line message, with no output written.
  `test_v3_route_fails_cleanly_without_opt_in` covers each refusal.
- **The README quickstart now gives 288 result rows; at `cedb3969` it gave 291.** The command is unchanged and still
  produces 16 reports, 16 page images and all 32 demo codes. The quickstart still gave 291 rows after simulation
  revision 5 began at `67f57a8`. The count dropped to 288 at `ed258aa`, which omitted calculated CBC indices when
  their formula inputs were missing. The registry entry `quickstart-v2` records the `cedb3969` run (revision 4,
  291 rows). The gate's informational `quickstart-v2-digest` step shows the recorded and observed revisions.
