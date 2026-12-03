# OCR evaluation adapters

The runner evaluates synthetic report pages. Its fresh command receives an image-only manifest. Its replay command receives a separate reference manifest and an existing decision stream. Use [the scoring protocol](lab-row-protocol.md) to interpret coverage, abstentions, row association and literal accuracy.

## Replay the bundled decision stream

Run from the source directory with Python 3.11 or later. Replay needs only the standard library.

```sh
python -B -S scripts/run_ocr_evaluation.py replay --manifest examples/lab-row-scoring/manifest.jsonl --predictions examples/lab-row-scoring/predictions.jsonl --protocol examples/lab-row-scoring/protocol.json --output replay-run
```

Use a new or empty output directory. `score.json` contains the same deterministic payload as the scorer. `run_receipt.json` records the input digests, scorer files, runtime, coverage and output digest. A validated replay attests to the input stream and scorer that were used for this run. Provenance of the original predictions comes from their producer receipt.

To attribute a replay to the fresh run that produced its predictions, add `--producer-receipt FRESH_RUN/run_receipt.json`. The replay accepts only a fresh-mode receipt whose recorded `output_sha256["predictions.jsonl"]` equals the scored predictions. It then records `producer` (mode, adapter ID, a digest of the adapter provenance, the receipt digest and the producer's input digests) in its own `run_receipt.json`. Without the option, the receipt is unchanged. Frozen and fresh streams for the same pages are therefore attributed separately. This is a **digest binding, not authentication**: any well-formed fresh receipt that records the same prediction bytes is accepted, including a deterministic rerun's. Keep the producer receipt with the predictions.

## Run fresh on image-only inputs

Create a JSONL input manifest with one record per page. Use exactly these fields.

| Field | Value |
| --- | --- |
| `schema_version` | Integer `3` |
| `report_id`, `view_id` | Nonempty strings |
| `page` | One-based page number. The report, view and page must identify one image. |
| `image_path` | Relative POSIX path to a single PNG, JPEG or TIFF below the input manifest directory |
| `image_sha256` | Lowercase SHA-256 of the original image bytes |
| `image_size` | List with width and height in native pixels |

Keep answer files and the scoring protocol outside the image-input directory. The runner sends page bytes to the configured adapter, in manifest order. Use upright, single-frame pages.

```sh
python scripts/run_ocr_evaluation.py fresh --manifest inputs/manifest.jsonl --adapter-config tesseract-config.json --output fresh-run
python -B -S scripts/run_ocr_evaluation.py replay --manifest reference/manifest.jsonl --predictions fresh-run/predictions.jsonl --protocol reference/protocol.json --output scored-run
```

The reference manifest must bind the same image digests, dimensions and page identities. Fresh output includes one status per page and explicit `timeout` or `failed` records with empty predictions on a page failure. A manifest, image, code or model verification failure aborts publication. Preserve the run receipt alongside predictions. Enable `"retain_raw": true` in either configuration to keep native per-page output and include it in the output hash ledger. These engines run one page at a time. Hardware use and stage times are runtime observations.

### Native Tesseract

Use `"adapter_id": "tesseract-native-v1"`, `"version": "5.5.2"`, `executable`, `executable_sha256`, `tessdata_dir`, `traineddata_sha256`, and `timeout_seconds`. Paths can be absolute or relative to the config file. `traineddata_sha256` maps `spa` and `eng` to the approved SHA-256 for each `.traineddata` file. Supply a verified executable for your platform and obtain both traineddata files separately. This profile runs native-resolution `spa+eng`, LSTM mode `--oem 1`, and single-block segmentation `--psm 6`, with TSV output. [Official command line documentation](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html) · [Official model families](https://tesseract-ocr.github.io/tessdoc/Data-Files.html)

### Optional PaddleOCR

Use a separate Python environment containing `paddleocr==3.7.0`, `paddlex==3.7.2`, `paddlepaddle==3.3.1`, and Pillow. Use `"adapter_id": "paddle-ppocrv5-cpu-v1"`. Set `text_detection_model_dir` and `text_recognition_model_dir` to local `PP-OCRv5_mobile_det` and `latin_PP-OCRv5_mobile_rec` folders. The `model_sha256` object has `detection` and `recognition` entries, each mapping `inference.json`, `inference.pdiparams` and `inference.yml` to its digest. The `package_versions` object maps the three pinned package names to their versions. The recorded defaults include two CPU threads, detector max side limit 4000, disabled document orientation, unwarping and text-line orientation, and native word boxes. No model downloads occur during inference. [Official PaddleOCR pipeline options](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)

The native Paddle word API may separate a decimal or unit into multiple fragments. For literal line assembly, change the adapter ID to `paddle-ppocrv5-cpu-line-assembly-v1`. This opt-in profile uses the same model and recognizes the same raw page output. It joins fragments only when they exactly match a single OCR line and align to the engine's own whitespace-delimited words. Each word uses the covering rectangle of its contributing fragments. The adapter retains native fragments for a line when the alignment fails and records the fallback reason. The first page's engine time includes Paddle predictor loading.

Both adapters use the existing positional row parser. Unit output requires one unambiguous recognized token to the right of the result. Reference text stays unpopulated. The parser can still send a row to review when the recognized text or geometry is ambiguous. Inspect retained raw output, review decisions and exact row counts when interpreting scores.

### Status-aware Tesseract

The positional parser pairs a test name with a number, so a row whose result is a printed absence, such as `No realizado` or `Not performed`, gets no candidate and scores as missing. The opt-in adapter ID `tesseract-native-status-v1` runs the same pinned engine and parser and then adds those rows. Its configuration has the `tesseract-native-v1` fields plus `status_lexicon`: a nonempty list of `{"literal": ..., "code": ...}` entries, each a printed absence literal and its HL7 data-absent-reason code. Derive it from the report profiles' glossary, for example every `absent_literals` entry of `scripts/lib/resources/coherent_report_glossary.json`. The runner checks the lexicon, removes it, and starts the engine with the pinned `tesseract-native-v1` configuration. A literal given two codes is rejected.

Each added row is an accepted candidate with reason `status_literal`, placed after the numeric candidates. Its `value` is the OCR text as read, joined with one space across a wrapped line, so a misread stays visible. Its `status` is the matched entry's code. The test name, the unit and their anchors follow the numeric candidates' conventions, and the value anchor is the first status word. A row is added only under these conditions:

- The parser made no proposal, accepted or review, on that line. Numeric rows are never duplicated.
- The status is the first cell after the test name in the result column. Under a recognized result heading, that column ends at the next word on the heading line, so a previous-result column is excluded. Where numbers are printed directly after the test names, their column bounds it too. A page with neither has no status rows.
- Matching ignores case, accents and repeated whitespace. It accepts an edit distance of at most 2 over the whole literal. A text that is equally close to literals with different codes is not proposed.

The run receipt names the ID and adds `lib/status_rows.py` to `source_sha256`. Its `status_rows` object records the revision, the lexicon with its SHA-256, and the status candidates per page. Score these predictions with a protocol that declares the status contract (`prepare_capture_scoring.py --status-contract`); a protocol without it rejects the candidate `status` key. The existing adapter IDs, their outputs and their receipts are unchanged. On the `cumulative-table` layout, the parser reads the previous-result column as its result column. It therefore already proposes a number on every row that has a previous value, and no status row is added there. The Paddle status variant is deferred.

## Multi-source orchestration: not needed yet

**Decision (Day 17, 2 December 2026):** the library does not define a multi-source orchestration interface (an adapter
Protocol, or a combiner of several engines on one page).

**Evidence.**
- **Engines.** The live library has two fresh engines, native Tesseract and PaddleOCR PP-OCRv5. Each runs alone
  through one adapter configuration, and is scored alone.
- **Adapters.** The status-aware Tesseract adapter is one adapter that wraps one engine's output. It is not a combiner.
- **Combination.** No production path combines sources. The only multi-source pipeline is the historical
  paired-photocopy adjudication (Paddle, Tesseract, optical check and VL), which exists only as frozen saved decisions.
  Its fresh reproduction needs a separate runtime that has not been recovered.
- **Shared contract.** The adapters share a small duck-typed contract (`from_config`, `provenance`, `recognize`,
  `verify_assets`), and replay receipts can now record which producer made a stream.

**Reopen when** a second production source must feed a combiner on the same page, for example a status reader voting
with a numeric reader, or a VL re-read adjudicating Tesseract. At that point define the adapter Protocol, a combiner
receipt that records every source's producer attribution, and paired tests against single-source baselines.

## Audit a locally built source archive

Use the independently checked allowlist, source ledger and archive contents. Both commands print a receipt, and a release audit also writes it to the requested path.

```sh
python -B -S scripts/audit_evaluation_artifacts.py inventory --source .
python -B -S scripts/audit_evaluation_artifacts.py release --source . --archive source.zip --report release-receipt.json
```

The receipt has `release_receipt_schema_version: 2`. Besides the ledger, builder, allowlist and LOINC catalog digests, it records:

- `source.git`: the checkout's HEAD `commit`, its `tree` and whether tracked files are `clean`, or `available: false` with a `reason`. git runs read-only, and only when the source is the directory that holds the audit's own code and has its own `.git`; git never looks above it. It needs git 2.44 or later. If a content filter comes from any configuration other than the machine's system or global one, as in a checkout that defines its own filter, the audit never runs `git status` and records no identity. This field is a claim made by the checkout, not a binding: the binding is `source.inventory_sha256`, the ledger digest.
- `runtime`: the Python implementation and version, the operating system, its release, the machine and `sys.platform`.
- `signoffs: []` and `publication: {"state": "unpublished", "evidence": null}`. An audit is neither a sign-off nor a publication, so every receipt states both as empty.

The CI workflow `.github/workflows/test.yml` has one job per operating system, `linux`, `macos` and `windows`. Each runs the [platform gate](reproducibility.md#run-the-gate) on the checkout, with Poppler installed on Linux and macOS, and keeps its `platform_receipt.json` and logs as an artifact. The optional replay of the pinned public punctuation benchmark is in `.github/workflows/benchmark-verification.yml`; it runs only on a manual dispatch with its input ticked, and retains the resulting JSON receipt. Which receipts count as qualification evidence is stated in [reproducibility and platform support](reproducibility.md#hosted-receipts-as-evidence).

## Measure generator throughput

Use the quick matrix for PDF, clean 144 DPI and mixed 144 DPI. The DPI matrix adds 300 DPI. The stress matrix also exercises long catalog names and bounds the pure tier-4 600 DPI workload.

```sh
python scripts/benchmark_generator.py --output benchmark-run --matrix dpi --count 80 --repetitions 5 --seed 42
```

Each condition runs with one, two and four requested workers. The receipt records cold and subsequent trial timing, physical pages and artifact hashes. Treat retained elapsed times as observations for that host and workload.

On POSIX hosts, each trial's `peak_process_rss_bytes` comes from the `wait4` rusage of the reaped generator. That rusage covers the generator and every worker process it waited for. The value is the highest single-process resident high-water mark in that set: a worker or the coordinator, whichever peaked. It is not memory summed across processes running at the same time. macOS reports it in bytes and Linux in KiB, and the receipt converts both to bytes. Each row of the warmed summary gives the largest such peak across that cell's trials and counts trials where the value was unavailable. Windows records the value as unavailable. Optional sampled aggregate resident memory is recorded when the runtime includes a supported process sampler.
