# Schema-v3 observation model

The D2 observation model provides Python types and JSON round-trips for normalized rows. A normalized row identifies one observation of an analyte. Its visible label carries the same `observation_id` and the literal text printed on the page. The opt-in PDF preview exercises the contract through the generator and validator.

## Generate and validate the PDF preview

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --case-namespace example-cohort --seed 42 --count 3 --workers 2 --output v3-pdf-run
python scripts/validate_synthetic_dataset.py --dataset v3-pdf-run \
  --expected-count 3 --verify-source --json-receipt
```

The preview uses the fixed synthetic scenario `glucose-repeat-draw-v1`. Each report contains two serum draws with distinct specimen and observation IDs. One glucose row is a quantity and the other exercises an inclusive comparison. The preview always writes coordinate sidecars. `--no-european` selects decimal points in the printed values. Custom dictionaries, terminology packs, simulated reference ranges and training exports require a different supported generation path. Schema 2 remains the default.

### Identity and artifacts

Choose one `--case-namespace` per independent population. It starts with an ASCII letter or digit and can contain up to 128 ASCII letters, digits, dots, underscores and hyphens. UUIDv5 uses a namespace derived from the project URL and the scenario ID. Names are compact JSON arrays of the identity kind and its inputs:

| ID | Name inputs after the identity kind |
| --- | --- |
| Case | Population name, integer seed, zero-based case index |
| Episode | Case ID, episode slot 0 |
| Specimen | Episode ID, zero-based draw slot |
| Observation | Episode ID, draw slot, observation slot 0 |

These inputs give the preview a stable prefix when the report count changes. The same population and seed produce the same IDs regardless of worker count, output path, and decimal display. Each manifest record carries its document ID, case and episode IDs, artifact paths, hashes, page count, and heading geometry. The coordinate sidecar uses schema version 2 and attaches `observation_id` to each physical `result_index` in PDF points. In every layout, consecutive rows that are not separated by a section heading share one exact edge, and a section heading meets the rows above and below it exactly. A row's bottom is computed with the same expression as the next row's top, so cells touch and never overlap, and the row scorer no longer refuses multi-row pages for overlapping cells. Sidecars from producers before Day 16c (except `cumulative-table`, which shared edges from Day 16b) can overlap by one float ULP, up to about 1e-13 pt. They still validate, but the scorer refuses their multi-row captured pages, so regenerate them before scoring.

The validator rereads the normalized observations, checks their scenario lineage, and compares each visible label to the projection of its linked observation. It independently reads the retained PDF and checks glyphs within the result cells and headings. The preview requires its normal black fill for result text and verifies the synthetic notice object. The receipt reports `artifact_integrity` and `pdf_text_geometry`. Pixel replay remains unavailable. `--verify-source` verifies the producer hashes, so a prior v2 run can use its original checkout for an exact-source match.

## Choose a report locale and layout

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --scenario glucose-absent-repeat-v1 --report-profile en-US --template-family stacked-panel \
  --case-namespace example-repeats --seed 42 --count 2 --workers 2 --output v3-us-repeats
python scripts/validate_synthetic_dataset.py --dataset v3-us-repeats \
  --expected-count 4 --verify-source --json-receipt
python scripts/audit_evaluation_artifacts.py dataset --dataset v3-us-repeats \
  --expected-count 4 --pdf-oracle poppler
```

The locale and layout flags enable a profiled PDF run for any of the current glucose scenarios. When one flag is supplied, the other defaults to `es-ES` or `sectioned-table`. Omitting both flags selects the historical v3 preview. Profiled runs reject explicit `--name-style` and `--european` overrides because the registry supplies those presentation rules.

| Profile | Paper | Date format | Decimal mark | Printable absence |
| --- | --- | --- | --- | --- |
| `es-ES` | A4 · 210 × 297 mm | `dd/MM/yyyy` | Comma | `No realizado` |
| `es-MX` | Letter · 612 × 792 pt | `dd/MM/yyyy` | Point | `No realizado` |
| `en-US` | Letter · 612 × 792 pt | `MM/dd/yyyy` | Point | `Not performed` |

The sectioned table repeats its localized column headings on continuation pages. The current fixture leaves its reference and flag cells blank. The stacked layout places name, value and unit in each observation block. Its reference and flag band is omitted when both are empty. These are authored presentation profiles for the pinned glucose fixture `2345-7`. The case namespace, observation IDs, canonical decimal strings, comparator meanings and `mg/dL` remain the same across profiles and layouts.

Profiled manifests identify the report profile, template family, layout and revision. Metadata binds the resource, trusted paper dimensions, glossary identity and the ReportLab Helvetica, Helvetica-Bold and Symbol metric digests. The local validators check the document frame and its printed fields. The Poppler audit verifies effective boxes and extracted text positions. The native PDFium check also reads declared boxes and text paint. Profiled PDF packages derive pixel dimensions from the actual pages.

## Print coherent routine panels (experimental)

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --scenario coherent-routine-v1 --report-profile es-MX --template-family sectioned-table \
  --case-namespace example-routine --seed 42 --count 6 --workers 2 --output v3-routine
python scripts/validate_synthetic_dataset.py --dataset v3-routine \
  --expected-count 6 --verify-source --json-receipt
python scripts/audit_evaluation_artifacts.py dataset --dataset v3-routine \
  --expected-count 6 --pdf-oracle poppler
```

`coherent-routine-v1` prints observations from the coherent panel model (see "Simulate coherent panel observations"
in [usage.md](usage.md)) in the profiled layouts. Each report is one synthetic case with a complete blood count, a
basic chemistry panel and a lipid panel: 26 codes. Sex, age and scenario come from the model's cohort stream.

- **Cumulative reports.** Every third report (index 2, 5, 8, ...) prints the first visit and the follow-up 28 days
  later. Each panel heading carries its collection date in parentheses, for example `Hemograma (02/01/2030)`, and
  these reports continue onto a second page. The header date is the latest collection date.
- **Typed absences.** A fixed schedule marks the RBC count not performed in report 4 of every 6, and glucose in report
  5 of every 6. Hematocrit, MCH and MCHC then become cancelled observations with their causes. Report 5 also shows the
  later glucose result.
- **Options.** The scenario always uses a report profile. Without either presentation flag it uses `es-ES` and
  `sectioned-table`. It cannot be combined with `--include-correction`, and `--min-loinc-coverage` cannot exceed
  `--count`. Reference ranges and flags are left blank.

Printed names, panel titles, sex labels and absence texts come from
`scripts/lib/resources/coherent_report_glossary.json`, which has one entry per profile. The two Spanish profiles use
their own terms, for example `Hemograma` and `Hematíes` in `es-ES` against `Biometría hemática` and `Eritrocitos` in
`es-MX`. The glossary is an authored engineering draft, and a terminology review is pending.

For a given namespace, seed and index, the normalized observations are byte-identical in all six profile and layout
combinations. Only the printed words, decimal mark, dates and paper change. Metadata records the digests of the panel
policy, its calibration and the glossary, and the validator rejects a run whose digests differ from the checkout.

| Check | Native validator | Poppler audit |
| --- | --- | --- |
| Observation values | Recomputed from the seed and compared | Not recomputed |
| Case, episode, specimen and observation IDs | Recomputed with the producer's code | Re-derived from the documented names |
| Visit dates, row order and the absence schedule | Recomputed with the producer's code | Re-derived from the documented schedule |
| Printed rows | Compared with the glossary projection | Projected from the glossary file itself |
| Header age and sex | Exact values from the producer's draw | Exact values from the documented cohort draw |
| Hard rules (formulas, sums, bounds) | Rerun on each visit | Rerun on each visit from the normalized file |
| Every absence justified by the printed sources | Yes | Yes |
| Policy, calibration and glossary digests | Compared with the checkout | Compared with the files beside the auditor |
| Coverage report | Recomputed | Recounted from the normalized rows |

As in the other v3 scenarios, normalized rows are linked to printed rows by `observation_id`, so the order checks
apply to the printed order and the normalized file may store its rows in any order.

The audit never runs the sampler, so a value that obeys every hard rule but differs from the seeded draw, such as a
glucose result moved by 10 mg/dL, is caught only by the native validator. A defect shared by the producer and the
native validator, such as swapped sex labels, is caught by the audit.

## Print a previous-result column (experimental)

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --scenario coherent-previous-v1 --report-profile es-ES \
  --case-namespace example-previous --seed 42 --count 6 --workers 2 --output v3-previous
python scripts/validate_synthetic_dataset.py --dataset v3-previous \
  --expected-count 6 --verify-source --json-receipt
python scripts/audit_evaluation_artifacts.py dataset --dataset v3-previous \
  --expected-count 6 --pdf-oracle poppler
```

Real cumulative reports print each test's earlier result beside the current one. Reading the earlier value instead of
the current one is a plausible and dangerous extraction error, and it is hardest to spot when the two texts are
identical. `coherent-previous-v1` prints that distractor on real pages.

- **The report.** Each report is one synthetic case from the coherent panel model (26 codes). Visit 1 is printed as
  the current result. Visit 0, 28 days earlier, is printed in the **previous-result column** immediately to its right.
  The header date is the current collection date.
- **The layout.** The scenario uses its own layout family, `cumulative-table` (layout `cumulative-table-standard`,
  revision 1). Its columns are test, result, previous result, unit, reference interval and flag. The family and its
  column widths are defined in `scripts/lib/resources/report_layouts_extended.json`, so the profile registry
  `report_profiles.json` and every existing layout are unchanged. The family is used only by this scenario, and the
  scenario only by this family.
- **The previous column's title** is a short label with the earlier date in parentheses: `Anterior (02/01/2030)` in
  `es-ES`, `Previo (02/01/2030)` in `es-MX` and `Previous (01/02/2030)` in `en-US`. Every title fits on one line at the
  9 pt body size, and titles repeat on continuation pages.
- **Absences.** By report index modulo 6:
  - 4: the RBC count is not performed at the current visit. Hematocrit, MCH and MCHC then become cancelled
    observations.
  - 5: glucose is not performed at the earlier visit, so the previous cell prints the absence text.
- **Units.** The unit column belongs to the printed row. It shows the current result's unit, or the earlier result's
  unit when the current result is absent, and is blank only when both are absent.

### Ground truth

| Artifact | What it holds |
| --- | --- |
| Visible row | The usual printed fields for the current result, plus `previous_value` (the literal printed in the previous column) and `previous_observation_id` |
| Normalized file | `{"results": [...], "previous_results": [...]}`. Each `previous_observation_id` names exactly one earlier observation of the same code, and each earlier observation is referenced once. Both lists join by ID, so their stored order is free. |
| Coordinate sidecar | A `previous_value` cell in every row, between `value` and `unit` |
| Training answer | Unchanged: only the six printed fields of the **current** rows. The extractor is expected to ignore the previous column. |

The normalized observations are byte-identical across the three profiles. Metadata records the panel policy,
calibration and glossary digests, as in `coherent-routine-v1`, plus `extended_layouts_sha256`.

### Checks and scoring

Both checkers verify the previous column as fully as the current one:

- its printed text, cell by cell;
- the dated title on every page;
- the identities and declared draws of both visits;
- the hard rules and the absence justification on each visit.

The native validator recomputes both visits from the seed. The Poppler audit re-derives the identities, dates,
schedule, column order and widths from the documented rules and resource files, without the producer.

The audit never runs the sampler. A consistent swap of the two visits' result values that keeps the IDs, dates and
statuses is therefore caught only by the native validator.

Capture projection carries `previous_value` as an optional cell, and capture scoring emits it as a distractor
polygon. In the anchored track of `score_lab_rows.py`, a value anchored in the previous column scores `wrong_column`,
even when its text equals the current text. The value field, the tuple and the association earn nothing. Per-field
credit is recorded per anchor, so the test-name and unit cells that the same proposal reads correctly in their own
cells keep their own per-field points. The transcription track matches rows by text alone, so it cannot tell an
identical previous value from the current one, by definition.

## Generate an original and a corrected report

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --case-namespace example-cohort --seed 42 --count 2 --include-correction --output v3-correction
python scripts/validate_synthetic_dataset.py --dataset v3-correction \
  --expected-count 3 --verify-source --json-receipt
```

`--include-correction` selects the fixed `glucose-repeat-draw-correction-v1` scenario. In this mode `--count` counts original cases. The generator appends one corrected report for the first case, so `--expected-count` counts one more PDF. The run retains separate PDF, visible label, normalized label, and coordinate artifacts for each report. Every original artifact matches the corresponding file from a plain preview run with the same inputs.

The original `RPT_000000` is version 1 with status `final`. The correction `RPT_000000_v2` is version 2 with status `corrected`, a later `issued_at`, and `replaces_report_id: "RPT_000000"`. The correction retains the case, episode, specimen, observation ID, and effective time. Its second observation changes from comparator `<=` to `<` and has status `corrected`. The first observation stays final. The corrected PDF shows its issue ID and correction notice and uses the same synthetic patient identifier as the original.

The validator requires the earlier original in the same case and episode and verifies each report's own artifacts and printed values. Its correction receipt distinguishes `reports` and printed `results` from `cases` and `unique_observations`. Coverage reports count printed rows across issues. Minimum LOINC coverage in correction mode counts distinct draws.

## Generate a cancelled observation and a later draw

```sh
python generate_complete_synthetic.py --schema-version 3 --format pdf \
  --scenario glucose-absent-repeat-v1 --case-namespace example-repeats \
  --seed 42 --count 2 --workers 2 --output v3-absent-repeat
python scripts/validate_synthetic_dataset.py --dataset v3-absent-repeat \
  --expected-count 4 --verify-source --json-receipt
python scripts/audit_evaluation_artifacts.py dataset --dataset v3-absent-repeat \
  --expected-count 4 --pdf-oracle poppler
```

In this PDF scenario, `--count` counts cases. Each case emits two consecutive reports. The first prints `No realizado` and leaves the unit empty. Its one glucose observation has status `cancelled` and uses this normalized result:

```json
{"kind":"absent","reason":"not-performed","reason_system":"http://terminology.hl7.org/CodeSystem/data-absent-reason"}
```

The report for the following day's draw contains one final quantity with a decimal string and `mg/dL`. Both issues have the same case and printed patient identifiers. The second draw has a new episode, specimen and observation ID. Each issue is version 1 with report status `final` and `replaces_report_id: null`. The report status describes its issuance. The observation status describes the measurement. `--include-correction` is incompatible with this scenario.

UUIDv5 uses the requested scenario's namespace. In the identity table above, the episode slot is now 0 or 1 and the draw slot is 0 within each episode. The first and second issue IDs for case index `i` are `RPT_{2*i:06d}` and `RPT_{2*i+1:06d}`. The validator checks the issue order and time, collection date and printed cells. Minimum LOINC coverage counts distinct observations of both kinds. The receipt separately counts absent and quantity observations.

This fixture has deliberately repeated absence targets. The split planner keeps those exact targets and their linked cases together, so the fixture cannot provide independent train, validation and test groups on its own. A train-only split is useful for a packaging smoke test. Its SFT and GRPO answers preserve both issues' printed rows. DPO includes the quantity issue under the existing numeric error policy. The package receipt counts the omitted absence-only issues and its index records `dpo_line: null` for each one. [FHIR R4 Observation](https://hl7.org/fhir/R4/observation-definitions.html#Observation.dataAbsentReason) · [FHIR R4 DiagnosticReport](https://hl7.org/fhir/R4/diagnosticreport-definitions.html#DiagnosticReport.status)

## Observation record

| Field | Meaning |
| --- | --- |
| `observation_id` | Opaque identifier for one measurement occurrence. Repeat observations can share a LOINC code, specimen, time, and value. The occurrence IDs are distinct within a report. |
| `specimen_id` | Opaque reference to the observation's specimen in the synthetic case. |
| `loinc`, `loinc_version`, `catalog_name` | Source terminology code, release version, and catalog label. The visible test name may use a locale-specific alias. |
| `effective_at` | ISO calendar date (`YYYY-MM-DD`) or date and time with seconds and a UTC offset. A date keeps day precision when no clock time is available. |
| `status` | Observation lifecycle state. The model uses the FHIR R4 status names. |
| `measurement_policy_id` | Reference to the synthetic measurement policy used to produce this result. |
| `panel_id` | Optional grouping identifier. |
| `result` | Closed set of result variants described below. |

Identifiers and other text fields are nonblank strings. Catalog membership, units, and code bindings use the generating input policy. The row parser checks the shape and data types of the references.

## Result variants

| `kind` | Other fields |
| --- | --- |
| `quantity` | `decimal`, `ucum` |
| `censored` | `comparator`, `limit_decimal`, `ucum`, `limit_policy_id` |
| `coded` | `answer_code`, `answer_list_id`, `answer_system`, `answer_list_version` |
| `titre` | `numerator`, `denominator`, `dilution_series_id`, `dilution_series_version` |
| `absent` | `reason`, `reason_system` |

Decimal fields are JSON strings with ASCII digits, an optional leading minus, and an optional decimal point followed by digits. The integer part uses no redundant leading zeros. In Python they are `Decimal` values. The serializer preserves trailing zeros and signed zero. For a censored result, the comparator is one of `<`, `<=`, `>`, or `>=`. The normalized record carries the reported limit and comparator. The visible label may use a glyph such as `≤` and locale-specific decimal punctuation.

The typed constructors check the same result invariants as the parser. For example, construct a reported hundred with `Decimal("100")` or `Decimal("100.0")` according to its reported precision. A positive exponent has no equivalent precision in this fixed-point representation.

Both titre components must be positive integers. A caller can supply the resolved dilution series keyed by `(dilution_series_id, dilution_series_version)` to check membership. The first model covers exact titre values. A censored titre or result interval requires a separate representation.

An absent result records why the value is missing. The observation status describes the lifecycle independently. A measured zero, a coded negative, and an absent result are different values of the result type. Extra and missing fields fail parsing, including value fields in an absent result.

## Link visible and normalized rows

`parse_observation_v3` validates a normalized row and `observation_to_json` serializes the typed record. `join_visible_observations` takes the visible rows and typed normalized observations. It returns the normalized observations in visible order after checking both sets of IDs and LOINC agreement for each pair. A renderer can assign a physical `result_index` and reuse the observation ID for its coordinate entry.

For example, two synthetic rows with LOINC `2345-7` can carry these identities and values:

| Visible order | Observation ID | Specimen ID | Normalized result | Printed value |
| --- | --- | --- | --- | --- |
| 1 | `obs_b` | `specimen_b` | Censored `<=` with limit `0.050` | `≤0,050` |
| 2 | `obs_a` | `specimen_a` | Quantity `87.40` | `87,40` |

The join yields `obs_b` and `obs_a` in that order even if the normalized records are stored as `obs_a`, then `obs_b`. The PDF preview checks each linked literal against the drawn cell.

## Project a training answer

After dataset validation, pass a report's loaded visible label to `project_v3_training_answer`. By default it returns a fresh `{"results": [...]}` object with exactly `test_name`, `value`, `unit`, `reference_range`, `flag`, and `panel` per row. It preserves printed strings, placeholders, repeated rows, and reading order across pages. IDs, normalized data, and coordinate metadata live in the source artifacts.

```python
import json
from pathlib import Path

from scripts.lib.observations import parse_observation_v3
from scripts.lib.training_answer import project_v3_training_answer

dataset = Path("v3-correction")
report_id = "RPT_000000_v2"
visible = json.loads((dataset / "ground_truth" / f"{report_id}.json").read_bytes())
extraction = project_v3_training_answer(visible)

normalized = json.loads((dataset / "normalized_ground_truth" / f"{report_id}.json").read_bytes())
observations = [parse_observation_v3(row) for row in normalized["results"]]
normalization = project_v3_training_answer(visible, task="normalization", normalized=observations)
```

The explicit normalization task joins typed observations by `observation_id`, checks the visible row's code, and adds the linked `loinc` as the only extra answer field. Project original and corrected issues separately from each issue's own label files. The [v3 training packager](usage.md#package-a-frozen-v3-split) applies this projection to the eligible issues of an accepted E2 assignment.
