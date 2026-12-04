# Working with a generated dataset

Read `reports.jsonl` first. Each record identifies a report, its two label files, the requested media and their SHA-256 checksums. Image paths are in page order. Resolve manifest paths relative to the dataset directory. A training example can span several pages.

The report headings use simulation tokens for people. The patient label begins with `SIM-CASO-`, its identifier with `SIM-ID-`, and the clinician label with `SIM-CLIN-`. The manifest's `report_id` identifies the generated document.

| Output | How to use it |
|---|---|
| `pdfs/` and `images/` | Read the vector report or test OCR on its page JPEGs. |
| `ground_truth/` | Compare extracted rows with the display spellings, decimal punctuation and units. The LOINC field is an annotation for the observation. |
| `normalized_ground_truth/` | Compare the underlying structured rows, where numeric values are strings with a decimal point and `test_name` carries the selected catalog term. A layout can reorder the printed rows, so avoid matching the two files solely by array position. |
| `metadata.json` and `coverage_report.json` | Inspect run settings, source and input fingerprints, software versions and observed code counts. |

## Choose the printed test names

The default `--name-style routine-es` uses a short Spanish label for each of the 32 demo codes. Printed section headings retain Spanish accents, including `Bioquímica básica`. The visible annotations carry the section title as printed when the layout includes headings. For example, the report distinguishes `Hematíes`, `Hemoglobina corpuscular media (HCM)` and `Hemoglobina`. Use `ground_truth/` to score the literal text on the page, and join to `normalized_ground_truth/` by report ID and LOINC to inspect the corresponding catalog term.

Use `--name-style catalog` to exercise terminology extraction with the earlier mix of code-bound Spanish and English names. This is the naming style used in starter v0.1.0. In a build with a larger pinned LOINC catalog, codes outside the 32-name lookup retain their catalog labels. A shorter printed name can change wrapping, pagination and cell coordinates. Always take the sidecar and image from the same run.

## Choose the capture conditions

The quickstart uses clean pages at 144 DPI. Omit `--tiers` for mixed simulated capture conditions, including blur, perspective and occlusion. The five comma-separated weights must be nonnegative and total one. The generator selects one tier per report and writes one JPEG per page in that condition. The labels describe the typeset document. A word visible in the PDF can be unreadable in a degraded JPEG.

Use `--format pdf` for vector output, `--format jpg` for page images, or `--format both` for both. JPEG output defaults to 300 DPI and accepts integer resolutions from 72 to 600. Choose a new or empty output directory for each run. List all options with `python generate_complete_synthetic.py --help`.

The generator automatically uses up to four render processes. For page images above 300 DPI the default is one process. Higher resolutions increase the number of pixels on every page. Set `--workers 1` to minimize concurrent memory use, or choose an explicit worker count after measuring a representative run. A fixed seed produces the same ordered report artifacts across worker counts on the same software and platform. Which output bytes also match across platforms, and which only within one runtime, is set out in [reproducibility and platform support](benchmarks/reproducibility.md#newline-policy).

## Plan, shard and resume a large run

A schema-v2 run composes reports in order, and the coverage schedule depends on the whole run. Plan the run once,
render its shards separately, then merge them. The merged dataset has the same report artifacts and training files,
byte for byte, as a one-shot run with the same settings. Only timing, worker counts and plan provenance in
`metadata.json` and `coverage_report.json` differ.

```sh
python scripts/plan_synthetic_dataset.py --plan run-plan --shard-size 250 --count 1000 --seed 42 --format both
python scripts/render_synthetic_shard.py --plan run-plan --shard-id 0 --output shard-0 --workers 4
python scripts/merge_synthetic_shards.py --plan run-plan --shards shard-0 shard-1 shard-2 shard-3 --output run
```

Sharded rendering and shard merging are not yet qualified on Windows. There, `render_synthetic_shard.py` and
`merge_synthetic_shards.py` exit with status 2 before reading or creating anything, with a message that names the
pending platform qualification (R4.3). Planning and one-shot runs without shards are not refused on Windows, but
Windows has not been gated yet.

The plan takes the generator's generation settings, such as `--count`, `--seed`, `--format`, `--dpi`, `--tiers`,
`--coordinates` and `--min-loinc-coverage`. It records each composed report together with the input, source and
coverage fingerprints. It rejects coverage that cannot be reached before any media is rendered. Changing the inputs or
the generator sources after planning stops rendering and merging. Make a new plan instead.

A shard renders in a hidden `.<output>.partial` directory next to its output. Each report commits as a unit only after
its files and completion receipt are complete. If a render stops, run the same command with `--resume`. It re-checks
committed reports and renders the rest again. A kernel advisory lock (`fcntl.flock`) admits one writer per shard. The
operating system releases it when its writer exits, so a resuming writer takes over without checking process IDs. A
Python without `fcntl` refuses to render shards. A published shard is never modified, and with `--resume` it is reused
as it is. The merge requires every shard of the plan exactly once, all rendered on the same runtime. It re-hashes every
copied byte and runs the native validator before it publishes the dataset. Schema-v3 PDF runs compose each report
independently and do not use plans.

## Simulate coherent panel observations (experimental)

The coherent adult routine-panel model samples the frozen policy in
`scripts/lib/resources/routine_panel_models.json` (draft, not reviewed by a laboratory specialist) into typed
schema-v3 observations. It is opt-in and does not change the default generator.

```sh
python scripts/simulate_panel_cohort.py --output cohort --count 1000 --seed 42 --visits 2 --edge-cases --workers 4
```

Each case keeps its own set points across visits. Within-person and analytical variation change from visit to visit,
and each comes from its own random stream, so the values do not depend on worker counts or on what else was ordered.
Hemoglobin and total cholesterol are built from their parts, so LDL plus HDL never exceeds total cholesterol. The
leukocyte differential always sums to exactly 100.0. HCT, MCH and MCHC are calculated from the measured values. A
calculated result whose inputs are missing, absent, censored, in another unit or from another specimen is never
replaced by an independent value. It becomes a cancelled observation with an HL7 data-absent-reason, and its cause is
recorded. `--edge-cases` adds labeled designed cases: a test not performed, a rejected and recollected specimen, and
partial orders. An independent checker re-verifies every hard rule from the printed values. The cohort is published
only if the checker passes. `receipt.json` lists absences by cause and redraws by scenario.

Audit a cohort against the policy's predeclared checks:

```sh
python scripts/audit_simulation_model.py --cohort cohort --output cohort-audit.json
```

The audit re-runs every hard rule. It exits with 1 if any of them fails. It also reports these soft checks:

- reference and emergent quantiles per sex and age band, with exact intervals;
- redraw rates at support bounds, with Wilson intervals;
- the anion-gap window;
- correlations within each stratum, never pooled;
- repeat-visit variation, against the cited within-person variation.

A stratum with fewer evaluable reports than the policy's minimum is marked underpowered. External comparisons are
reported as untested, because the policy licenses no external data. A laboratory-medicine review is still required
before any plausibility claim.

To print these observations as PDF reports in the Spanish (Spain), Spanish (Mexico) and US English profiles, use the
schema-v3 scenario `coherent-routine-v1`; see "Print coherent routine panels" in
[dataset-schema-v3.md](dataset-schema-v3.md).
To print a case's earlier result in an adjacent previous-result column, use `coherent-previous-v1`; see "Print a
previous-result column" in the same document.

## Compile the reviewed routine terminology pack (D4, draft)

`scripts/lib/resources/routine_pack_allowlist.json` lists 85 reviewed codes for a broader routine catalog:

- the 32 demo codes;
- INR;
- 52 additions across hematology, chemistry, liver, kidney, iron and anemia, lipids, thyroid, coagulation and urine
  chemistry.

Each entry records the LOINC 2.82 axes, its unit, a synthetic sampling envelope, optional display thresholds and any
calculation. Compile it against your licensed local LOINC release:

```sh
python -m scripts.lib.build_terminology --release /path/to/Loinc_2.82 --profile routine --output-pack routine-pack
python generate_complete_synthetic.py --terminology-pack routine-pack --count 400 --min-loinc-coverage 3 --format jpg --output run
python scripts/validate_synthetic_dataset.py --dataset run --terminology-pack routine-pack --expected-count 400 --verify-source
```

The compiler stops on a conflict: a unit that does not match the term's property, an arbitrary unit other than the
term's example unit, an ambiguous or unlicensed alias, a coded answer outside its normative list, a calculation that
differs from the engine's formula, or a panel naming an unknown code. It quarantines an entry that no longer applies:

- changed axes;
- an inactive or order-only term;
- an unsupported result kind;
- an expired permission;
- a calculation without an engine formula or with an excluded source.

Calculated results, such as absolute leukocyte counts, reticulocytes, the cholesterol ratios, non-HDL cholesterol,
UIBC, the BUN/creatinine ratio, the anion gap and the CBC indices, are printed only when the report also shows their
sources. They are always computed from those values. The pack adds `measurement_policies.json` and `coverage.json`,
and loading the pack checks both again. The values are synthetic and the pack is a draft: a laboratory-medicine review
is pending. PDF and JPEG runs both validate. Helvetica-Bold section headings use a non-embedded base-14 font, so PDF
readers substitute it, and a few glyph tops ("í", "f", "O") sit up to 0.07 pt above the font's declared ascent. The
validator therefore allows 0.02 em of vertical slack, and only for heading glyphs.

## Plot dataset coverage

From the project root, run this after generating a schema-v2 dataset. Choose a new filename for the chart.

```sh
python scripts/analyze_synthetic_dataset.py --dataset demo-run --rare-at-most 5 --html coverage.html
```

Open `coverage.html` in a browser. The tool also writes the analysis as JSON to stdout. It reads one visible label file per report, verifies its recorded checksum, and counts the rows assigned to each eligible LOINC. The chart shows missing and rare codes, how many result rows the ten most common codes account for, and how reports vary in pages, row counts, columns and capture tier. Page counts and tiers come from the manifest. Use the validator to check media integrity and source fingerprints.

## Check which test a value belongs to

Generate the 16-report quickstart with coordinates and validate the resulting files.

```sh
python generate_complete_synthetic.py --coordinates --count 16 --seed 42 --workers 2 --format both --tiers 1,0,0,0,0 --dpi 144 --output spatial-run
python scripts/validate_synthetic_dataset.py --dataset spatial-run --expected-count 16 --verify-source
```

The manifest's `coordinates` entry points to a JSON file for that report. Each page has its own width, height and rows. Each row's zero-based `result_index` selects the corresponding entry in the **visible** label's `results` array. Its `loinc` identifies the test. The sidecar records the SHA-256 of that visible label, so predictions can be scored against the labels used for that rendering.

Rows and cells use rectangles `[left, top, right, bottom]` in PDF points, measured from the top-left corner of the page. Pages start at 1. Each field has a rectangle covering its allocated table cell, including whitespace and wrapped lines. Blank visible columns also have rectangles. When extracting from a clean JPEG, use the actual pixel dimensions in the page's `image` entry. To convert a PDF point to pixels, multiply x by `image.width / page.width` and y by `image.height / page.height`. The two ratios account for raster dimension rounding.

For vector-only extraction, use `--format pdf --coordinates`. Image coordinates currently support clean tier 0. The CLI requires `--tiers 1,0,0,0,0` for image runs with coordinates because other tiers can rotate or warp the printed cells.

PDF and combined runs also include `pdf_headings.jsonl` with one section-layout record per report. The report metadata declares `pdf_heading_revision: 1`. Each page entry names its first result by index and lists pairs of result indices and heading rectangles in the same top-left coordinate space. Continuation pages repeat the full section title before their first result in that section. The validator reads the PDF glyphs in these rectangles and compares them with the visible labels. With result coordinates, it also checks each heading against its following row. A successful validation reports `pdf_section_headings: verified`. Earlier PDFs and JPEG-only runs report `unavailable`.

For schema-v2 PDFs, validation checks every page against the portrait A4 canvas, including when coordinates are disabled. It also checks the declared MediaBox when PDFium can read it directly from the page. An A4 crop over an oversized MediaBox fails this check.

For retained PDFs with result coordinates, validation compares the text extracted from each cell with its visible label. It accepts canonical Unicode equivalents and line wrapping while preserving punctuation, unit spelling, and spaces within each printed line. This check uses the PDF text layer and cell geometry. JPEG-only runs have no retained PDF text to compare.

To score an extraction, supply one point inside the printed test name and one inside the value paired with it. Use the center of each predicted word or field box. For example, save these two predictions from the first quickstart PDF as `predictions.json`.

```json
{
  "report_id": "RPT_000000",
  "predictions": [
    {"page": 1, "test_point": [55, 147], "value_point": [294, 147], "value_text": "6,79"},
    {"page": 1, "test_point": [53, 159], "value_point": [294, 159], "value_text": "4,87"}
  ]
}
```

```sh
python scripts/score_row_associations.py --coordinates spatial-run/coordinates/RPT_000000.json --ground-truth spatial-run/ground_truth/RPT_000000.json --predictions predictions.json
```

Both predictions pair the correct cells and match the printed values. The scorer credits two of 17 expected rows. If you exchange the two value points together with their text, both values still transcribe their selected cells correctly, but the scorer reports two wrong-row links and zero correct associations. For pixel positions from an unlabelled prediction file, add `--space image-pixels`. The [image-to-row example](../examples/image-to-row/README.md) declares its pixel space and original page dimensions in its output, so the scorer can use them directly. Scoring a single page of a multi-page report still counts all expected rows in the report.

`association` measures correct test-to-value links. `association_and_exact_value` also requires a character-for-character match to the printed value. Precision divides distinct matched rows by all submitted predictions, and recall divides them by all expected rows. Duplicate submissions can earn a row credit only once. The score evaluates the supplied locations and value text. It does not run OCR or check the extracted test-name spelling.

## Read a validation receipt

For the opt-in schema-v3 repeat-draw PDF preview, see the [generation and validation command](dataset-schema-v3.md#generate-and-validate-the-pdf-preview).

Use `--json-receipt` to emit a versioned JSON document to stdout on success or a handled validation failure. Redirect stdout to a file to save it. Diagnostics go to stderr in receipt mode. Exit codes remain 0 for success and 1 for validation failure. Argument parsing errors still exit 2.

```sh
python scripts/validate_synthetic_dataset.py --dataset spatial-run --expected-count 16 --verify-source --json-receipt > validation-receipt.json
```

`receipt_schema_version` is 3. `dataset_schema_version` identifies the input format independently. For a completed schema-v2 scan, `reports_sha256` hashes the exact `reports.jsonl` bytes read during validation. `source_verification_requested` records whether the caller enabled exact generator source matching with `--verify-source`.

Each entry in `checks` has a status of `pass`, `fail`, or `unavailable`. Failures and unavailable checks include a reason code.

| Check | Scope |
| --- | --- |
| `artifact_integrity` | The completed schema-v2 scan, including the manifest, input and artifact checksums, format checks, labels, coverage, and source checks when requested. A failure during another check can leave this scan incomplete. |
| `pdf_text_geometry` | Result-cell text compared with its coordinate geometry in a retained PDF. JPEG-only runs report `no_retained_pdf`. PDFs without result coordinates report `no_result_coordinates`; heading verification remains available separately in `pdf_section_headings`. |
| `raster_replay` | Pixel comparison against a fresh render. R1.2 reports `not_implemented`, including for runs containing both PDF and JPEG. |

A check interrupted by an earlier mismatch reports `validation_incomplete` unless the receipt identifies that check as the one that failed. Completed checks retain their status when only the caller's `--expected-count` differs. A pre-manifest legacy run keeps its legacy verdict and reports `legacy_validation` for artifact and PDF proof. A run that cannot start reports `validation_not_started`.

Schema-v2 validation checks managed media, labels, coordinate files, and declared streams inside the resolved dataset root in every format. It verifies regular-file types before reading and reconciles each managed media and label directory against the manifest, including unexpected directories and broken links. Existing aliases may resolve within the selected root where that artifact type permits links. A selected root can itself be a directory alias. Keep the dataset unchanged during the scan. Caller-supplied terminology and input directories are checked through their own contracts. Unrelated outputs such as `splits/` can live alongside the generated directories.

For simulation revisions 4 through 6, validation also checks seed consistency. It derives the first report seed from the integer in `metadata.json` using `Random(str(seed)).getrandbits(53)` and offsets it by each zero-based manifest position modulo `2**53`. This checks agreement between metadata and manifest order. Earlier revisions retain their historical unique-integer check. Report seeds fit the JSON safe-integer range. A run seed can be wider, so preserve its exact decimal value when moving metadata through other tools.

For the same revisions, `artifact_integrity` also checks that `metadata.json` declares five finite nonnegative tier weights totaling one within the generator's tolerance. Each report with JPEGs must declare a tier with positive weight. PDF-only reports declare `null` for their tier. This verifies eligibility under the recorded settings. Pixel replay has its own receipt entry.

Simulation revisions 4 through 6 also require a nonblank `python_version` and a `runtime_versions` object with nonblank version strings. Every format records `reportlab` and `numpy`. JPEG-producing formats also record `opencv`, `Pillow`, `pypdfium2`, and `PDFium`. Additional named version strings can record other dependencies. The validator accepts producer versions from other environments, including with `--verify-source`, which compares generator source digests.

## Inspect results and flags

The ordinary command leaves reference intervals empty and flags null. For a fixture that exercises those fields, pass `--simulated-reference-ranges`. The page footer then identifies displayed intervals and flags as simulated. Values, intervals and patient profiles are software test fixtures. They have no clinical validation.

Custom numeric minimum and maximum values define the inclusive bounds for the generated result. Choose finite bounds that contain at least one value at the report's precision. For example, a result printed to hundredths fits within `1.201`–`1.210` at `1.21`. Neither neighboring hundredth fits within `1.201`–`1.204`. An invalid range, unsupported code or incompatible unit stops generation before rendering and identifies the affected code. Simulated reference intervals are a separate report field.

The validator checks both result labels against the original input bounds for datasets created with simulation revision 5. For a custom run, supply the original `--data-dir` to the validator. Earlier schema-v2 datasets retain their historical admission rules. Use `--verify-source` with the matching generator checkout to verify source fingerprints for an archived run.

For a [compiled terminology pack](../TERMINOLOGY.md#compile-a-portable-local-pack), use `--terminology-pack` in generation and validation. Pack-backed runs use simulation revision 6 of schema v2 and write `input_receipt.json` alongside the dataset manifest. The validator independently verifies the supplied pack's inventory and admission decisions, compares them with the run receipt, and checks both labels against the resolved bounds. The pack option and `--data-dir` are mutually exclusive.

## Independently audit retained artifacts

Run the artifact auditor on a generated schema-v2 dataset or a schema-v3 PDF preview. Supply the expected number of manifest reports. For a schema-v3 correction run, count the original and the corrected issue as separate reports.

```sh
python scripts/audit_evaluation_artifacts.py dataset --dataset spatial-run --expected-count 16 --pdf-oracle poppler > artifact-audit.json
```

The versioned receipt records the metadata and manifest hashes, declared and observed inventory counts, media decoder versions and the outcome of each check. The auditor reads the manifest-listed bytes, verifies their digests, decodes the media, checks label identities and verifies coordinate coverage. Exit code 0 means the requested checks passed. Exit code 2 means an integrity check failed or requested coverage was unavailable. Diagnostics go to stderr.

`--pdf-oracle poppler` requires `pdfinfo`, `pdftotext`, and retained PDFs with coordinates. It compares the text layer of each declared result cell to its visible label and detects words that extend past a cell's left or right edge. The receipt records this as `pdf_cells`. Without the option, PDF page checks use PDFium and `pdf_cells` reports `unavailable`. Rendered visibility and JPEG text readback require separate checks. View registration is unavailable in this preview, so `--require-registration` produces a failing receipt.

## Replay frozen benchmark scores

The [versioned registry](benchmarks/baselines-v1.json) records the pinned inputs, published expectations, scorer hashes, and scope of each baseline. The score replay runs offline with the Python standard library.

```sh
python -S scripts/audit_evaluation_artifacts.py replay --baselines docs/benchmarks/baselines-v1.json --baseline row-association-example-v1
python -S scripts/audit_evaluation_artifacts.py replay --baselines docs/benchmarks/baselines-v1.json --baseline paired-photocopy-v1
python -S scripts/audit_evaluation_artifacts.py replay --baselines docs/benchmarks/baselines-v1.json --baseline ocr-punctuation-v1 --asset /path/to/benchmark.zip
```

Supply the [pinned punctuation ZIP](https://huggingface.co/datasets/AdrianPerez3/medextract-synthetic-lab-reports-starter/tree/9661d72f3b6163ad883699d02d225c565e04f587/benchmarks/ocr-punctuation-v1) as a local file. Replay verifies the ZIP digest, the complete checksum inventory, the scorer files and the published table before comparing scores. Punctuation compares seven methods overall and in four published groups. Its 23 terminology errata remain in the OCR denominator. Paired replay compares six methods over the two views of 280 rows. The saved TSV also replays its swapped-row control.

The JSON receipt on stdout records the requested scope, source and data revisions, input hashes, checks, and measured results. Exit code 0 means the frozen scores matched. A missing requested asset, integrity failure, or scope without a score replay returns 2 with a diagnostic on stderr. Use the quickstart and source-allowlist registry entries for regeneration. Historical aggregate entries record published counts. Fresh OCR inference has its own runtime and evidence requirements.

## Split reports for training and evaluation

For audited schema-v3 PDFs, use the [group-aware evaluation split planner](benchmarks/split-policy.md) and the [v3 packager](#package-a-frozen-v3-split). The planner binds the assignment to the audited input and keeps related report issues together. Several datasets can be planned together, for example the same cohort rendered in several locales and layouts: repeat `--dataset`. Rendered copies of one case always stay in one partition. Each plan also writes stratum denominators (`split_strata.json`). `scripts/verify_evaluation_splits.py` re-checks a plan, and optionally its package, independently. See [split-policy.md](benchmarks/split-policy.md).

For registered evaluation pages, use the [versioned lab row and decision scorer](benchmarks/lab-row-protocol.md). It reports row association, literal accuracy, review workload, and image coverage.

After generating the quickstart dataset, run the splitter from the project root.

```sh
python scripts/package_training_data.py --dataset demo-run --split 80,10,10 --seed 42
```

The default JPEG-enabled run writes three unsplit files. SFT contains the target for supervised fine-tuning, DPO pairs each target with an intentionally corrupted answer, and GRPO pairs a prompt with a solution for scoring. PDF-only runs omit these image-based streams.

Before publishing schema-v2 splits, the packager checks each conversation's role order and requires one `<image>` marker in the user message per referenced page. A multi-page report has one training example containing all its page images in order.

Use the files in `demo-run/splits/` for training and held-out evaluation. The top-level files contain every report, including those assigned to validation and test. Their image paths resolve from the dataset root. In the default split folder, image paths in split JSONL files resolve from that folder. If a custom output directory is on another Windows volume, the receipt's `image_path_base` identifies the original dataset as the base. The splitter keeps each report together across formats and groups reports that share an exact target or identical JPEG page bytes. On a small dataset the realized fractions may differ from the requested percentages.

`report_splits.json` lists report IDs by split. In `packaging_report.json`, each format's `source` is a filename relative to the dataset root, and each split's `file` is relative to the directory containing the receipt. The default receipt records the dataset as `..` and the output directory as `.`.

## Package a frozen v3 split

Keep the accepted `evaluation_splits.json` and `split_receipt.json` together. Use the exact audited PDF dataset that produced them.

```sh
python scripts/package_training_data.py --dataset v3-pdf-run \
  --evaluation-splits v3-splits/evaluation_splits.json --output v3-training
```

The v3 route uses the recorded policy and seed. It verifies the exact assignment bytes and replays the grouping and allocation from the current validated source. It excludes quarantined reports from all streams and their image files. The output defaults to the dataset's `training` directory and must be new or empty.

The package contains `sft_{train,val,test}.jsonl`, `dpo_{train,val,test}.jsonl`, and `grpo_{train,val,test}.jsonl`, including empty files for excluded partitions. Each record points to ordered lossless 144-DPI PNGs under `images/<partition>/`. The model input contains one `<image>` marker for each PNG. If an exact decoded page appears across frozen partitions, packaging fails before publication. The packager preserves the report assignment.

The JSONL follows the repository's ms-swift conversation format. SFT and DPO share the chosen assistant response. DPO adds a `rejected_response` with one synthetic transcription mistake and the same prompt and images. GRPO carries `solution` outside the model prompt. For ms-swift, resolve relative image paths from the package root, for example with `ROOT_IMAGE_DIR` in versions that expose it. Pass explicit partition filenames so the trainer uses the frozen split. GRPO needs a reward that checks the structured laboratory answer. TRL has its own adapter and model-processor contract. [ms-swift datasets](https://swift.readthedocs.io/en/v3.12/Customization/Custom-dataset.html) · [Multimodal GRPO](https://swift.readthedocs.io/en/v3.12/BestPractices/GRPO-Multi-Modal-Training.html) · [TRL formats](https://huggingface.co/docs/trl/dataset_formats)

The default `extraction` task preserves the literal printed rows. Pass `--task normalization` to add LOINC to the answer and request it in the user prompt. Occurrence identities and per-page provenance are held in the source and package index. Keep the package's `example_index.jsonl` and `packaging_report.json` with the assessment artifacts. The receipt binds the source, frozen split inputs, renderer versions, stream and index hashes, and exact example counts.

For the [absent-result and repeat-draw scenario](dataset-schema-v3.md#generate-a-cancelled-observation-and-a-later-draw), `line` indexes the SFT and GRPO examples within their partition. `dpo_line` indexes the DPO example within that partition or is `null` when the report contains only an absent result. The receipt records per-partition omissions under `dpo_skips.absent_only`.
