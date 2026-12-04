# E3a lab row protocol v1

The [scorer](../../scripts/score_lab_rows.py) compares a frozen reference manifest to a separate decision stream. It runs offline with Python's standard library. Generate and verify image bytes, registration, and visibility before preparing the manifest. The scorer validates declared frame identity and registered geometry. The CLI consumes those declarations without opening images or invoking an OCR engine.

```sh
python -S scripts/score_lab_rows.py \
  --manifest examples/lab-row-scoring/manifest.jsonl \
  --predictions examples/lab-row-scoring/predictions.jsonl \
  --protocol examples/lab-row-scoring/protocol.json
```

Use `--baseline BASELINE.jsonl` for transitions from a second run on the same ordered pages. Use `--summary` to omit page, row, and proposal evidence from stdout. Invalid input exits 2 with a diagnostic on stderr and an empty stdout.

## Protocol and page records

The protocol JSON has integer `protocol_schema_version: 1`, `coordinate_space: "image-pixels"`, and `track: "anchored"` or `"transcription"`. Optional `manifest_sha256` pins exact manifest bytes. Optional `assignment_sha256` records the selected E2 assignment digest as provenance. Every result records the exact manifest, predictions, protocol, and optional baseline SHA-256.

Both JSONL streams require one object for each page in manifest order, including empty pages. Their shared fields are integer `schema_version: 3`, `report_id`, `view_id`, one-based `page`, `image_sha256`, and `image_size: [width, height]` in native pixels. Page identity is the unique `(report_id, view_id, page)` tuple. Keys, digest, and size agree exactly.

The reference page also has `rows` in reading order. Each row has an opaque `observation_id`, unique within the report view, and `cells` with all four fields `test_name`, `value`, `unit`, and `reference`. Reference IDs and expected text belong to the scoring input; prepare a separate image-only manifest for inference.

| Cell visibility | Scoring evidence |
| --- | --- |
| `visible` | Nonempty literal `text` and a convex `polygon`. |
| `blank` | `text: ""` with the polygon of the visible empty cell. |
| `absent` | The field has no applicable cell. Omit text and polygon. |
| `unreadable`, `clipped` | Omit text. Supply a polygon only for the registered portion present on the image. |

Polygon vertices follow convex boundary order in continuous top-left, y-down pixel coordinates. Frame membership uses `0 ≤ x < width` and `0 ≤ y < height`. Distinct cells can share boundary segments. Their interiors cannot overlap. An anchor exactly on a polygon edge earns no cell credit. Optional `distractors` supply a different `column` name and its polygon, for example `previous_value`. Typed distractors make wrong-column evidence explicit. Outline envelopes serve as a search filter. The actual polygon determines membership.

The prediction page has `engine_status` of `completed`, `skipped`, `timeout`, or `failed`, plus `predictions` and `decisions`. A non-completed page has two empty arrays. It remains in expected coverage. A missing page record is invalid.

- Each candidate has a page-unique `prediction_id`, `anchors` mapping applicable fields to `[x, y]`, and `fields` mapping emitted fields to literal strings. Use an empty anchor object for transcription-only comparison. A nonempty emitted field needs its own anchor for anchored field credit. Optional `confidence` lies in [0,1].
- Each decision has a nonempty, unique list `candidate_ids`, `status` of `accepted` or `review`, the matching `image_sha256`, and a `reason`. An acceptance has `selected_id` from its candidate list. A review has no selection. Every candidate belongs to one decision, so alternate readings and repeated selected submissions have explicit denominators.

## Metrics and errors

- **Association** requires both the name and value points in the corresponding cells of the same eligible row. Text equality is independent of this metric. Per-field precision uses all accepted nonempty emissions of the field, and recall uses its visible reference cells. A field earns credit only by exact text at its own corresponding anchor. A cross-row proposal may locate one field correctly while failing row association.
- **Complete tuple** recall uses rows with a visible name and value. It requires correct association, exact literals for every visible cell and no fabricated nonempty output in blank, absent, unreadable, or clipped fields. Nonvisible fields remain in the visibility and fabrication inventory. Precision uses all accepted decisions. Review-only and technical-failure rows retain eligible recall support.
- **Duplicates and review** use separate denominators. An identical accepted tuple can yield at most one credit per row. Disagreeing accepted same-row tuples mark the row ambiguous and receive no literal or code credit. Every acceptance still counts in precision. Report the number of review proposals, distinct associated review rows, and unassigned proposals. For a review to be assigned, every candidate in it must resolve to the same row. Selective metrics distinguish associated-row risk and coverage from the fraction of uncredited proposals. Undefined ratios are JSON null.
- **Literal errors** preserve all code points, including comparator, sign, decimal punctuation, trailing zeros, and unit symbols. The numeric diagnostic interprets only an optional comparator and a signed plain decimal. No numeric conversion qualifies a literal match. Keep concurrent flags and choose a headline by precedence from row/column geometry and other positioning errors, to fabricated output, ambiguity, comparator errors, sign and power-of-ten errors, other field/value errors, and format-only differences. Report signed value-anchor row offsets when both core anchors land in their respective columns of different rows.
- **Transcription** compares page-local multisets of printed field strings and eligible literal tuples. Its results are reported under `transcription`. Association, anchored tuple, review localization, and terminology metrics are unavailable on this track.
- **Terminology** is opt-in with `loinc_version` in the protocol and matching reference and prediction page versions when they contain terminology data. A candidate may emit `canonical_code`. Each reference row can declare `terminology: {"code": "2345-7", "eligible": true}`, with optional `ambiguous_alias`. Ineligible gold rows require a `reason`, for example a published erratum. Gold support and submissions on known ineligible associated rows are excluded from terminology and remain in OCR. An unlocated predicted code counts against micro precision. Macro averages use gold-supported codes, omitting undefined class ratios. Predicted-only code submissions have their own count. The reference defines scoped eligibility; the scorer performs no terminology lookup.

## Status contract (opt-in)

Printed typed absences, such as `No realizado`, `Not performed` or `Calculation error`, are statuses, not numbers. The status contract scores them separately. It is opt-in: without it, the scorer rejects every key below as an undeclared field, and every manifest, protocol and score stays byte-identical.

- **Protocol.** Integer `status_contract: 1` declares the contract, together with `status_lexicon`: a nonempty list of `{"literal": ..., "code": ...}` objects, sorted by literal and then code, without duplicates. The codes are HL7 data-absent-reason codes, for example `not-performed`. Literals are whitespace-folded (runs of whitespace become one space, ends trimmed) before any comparison, and one folded literal has one code. The contract requires anchored scoring.
- **Reference rows.** Every row then carries `result_kind`, one of `quantity`, `censored`, `coded`, `titre` or `absent`. An absent row also carries its `status` code, which must be a lexicon code; other rows have none. A visible printed value must agree with the lexicon: an absent row prints a literal of its own code, and any other row prints no lexicon literal.
- **Candidates.** A candidate may add a nonempty `status` code. Its printed text stays in `fields.value`, which alone decides literal credit. Accepted proposal evidence repeats the code.
- **Preparing a manifest.** `scripts/prepare_capture_scoring.py --status-contract` writes the row kinds and codes from the normalized labels, and the lexicon from the dataset's own glossary: all six absence literals of each report profile for the coherent scenarios, and the profile's absent literal (`not-performed`; `No realizado` for a dataset without a report profile) for the glucose scenarios. It refuses a printed value that disagrees with that lexicon.

With the contract, the summary, and each page-level stratum summary, gains a `status` section:

- **`rows_by_result_kind[kind][outcome]`** gives every reference row exactly one outcome: `exact`; `misread` (the `wrong` row state: a candidate is associated with the row, but its tuple is not exact); `mislocated` (a row that would otherwise be `missing`, while an accepted candidate that failed association with `wrong_row`, `wrong_column`, `boundary` or `outside_cell` has its value anchor strictly inside one of the row's own cells; distractor columns are not the row's cells. Only those four flags count: a candidate with its value anchor inside the row's own value cell but no test-name anchor, or one off the page (`missing_anchor`, `outside_page`), leaves the row `missing`); `missing`; and `review`, `ambiguous` or `unavailable` as in `row_states`. This is a row-recall-only view: unplaced candidates have no result kind, so precision and candidate counts are not stratified by kind. Each page row's evidence adds `result_kind`, `outcome` and `status_class`.
- **`status_classes`** sub-classify misread rows by their single submitted value, compared as folded literals. `status_as_value`: the row printed a status, and the submitted nonempty value is not a lexicon literal. `wrong_status`: the row printed a status, and the submitted value is a different lexicon literal. `value_as_status`: the row printed any other result kind, and the submitted value is a lexicon literal. A misread with no such value error, for example a wrong unit or a whitespace-only difference, has no class.
- **`status_code`** scores submitted codes on their own. `submitted` counts accepted candidates with a code. `agree` and `disagree` count rows, at most one credit per row, as for terminology codes: a row that is not ambiguous and has at least one code among its associated candidates agrees when those codes are exactly its `status`, and otherwise disagrees; a code on a non-absent row disagrees. Identical duplicate tuples on a row therefore give one credit, and an ambiguous row receives neither. A code on an unassociated candidate is only submitted. A literal-exact status without a code, or with a wrong code, keeps its `exact` row outcome.

Paired views must also agree on each observation's `result_kind` and `status`.

## Strata and transitions

Give a page `strata` as a string-to-string map, for example `{"profile":"es-ES","tier":"clean"}`. Scores are separately aggregated for each stratum. For declared paired views, the protocol can specify `paired_conditions: ["clean","copy"]`; every manifest page must then carry `pair_id` and `condition`. Each pair has one distinct report view per condition and the same observation inventory. Each report view belongs to one pair and condition. Readable text, physically absent fields, and terminology agree across conditions. Visibility may change. Transitions match by declared pair and observation, and report explicit unavailable states. Baseline transitions stay bound to the identical page inventory and occurrence labels.

The frozen [worked example](../../examples/lab-row-scoring/score.json) includes equal adjacent values, a previous-result column, a lost comparator, a signed value, exact unit glyphs, conflicting duplicates, a clipped result, and an explicit timeout. The reference and prediction files are synthetic scoring controls.
