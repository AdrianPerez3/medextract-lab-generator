# Capture geometry, readback and strict replay

R3.2 adds three commands around the detached [capture recipes](capture-recipes.md). They leave capture bundles,
schema-v3 PDF datasets and the E3 scorer unchanged. All inputs are synthetic.

```sh
python scripts/project_capture_views.py --dataset v3-us --captures viewed-camera --output viewed-camera-geometry
python scripts/validate_capture_views.py --dataset v3-us --captures viewed-camera \
  --projection viewed-camera-geometry --verify-raster --json-receipt
python scripts/prepare_capture_scoring.py --dataset v3-us \
  --view clean viewed-clean viewed-clean-geometry --view camera viewed-camera viewed-camera-geometry \
  --output scoring-clean-camera
```

## Projection bundle

`project_capture_views.py` validates the dataset and the capture bundle first, then writes a new directory with
`projection.jsonl` and `metadata.json`. There is one record per page view, in capture order. Each record has
`projection_schema_version: 1`, the policy IDs and these fields.

| Field | Meaning |
| --- | --- |
| `view_id`, `page`, `page_count` | The existing capture page artifact and its one-based PDF page |
| `source_report_group_id` | `srg-` and the first 32 hex digits of the SHA-256 of `["medextract-source-report-group-v1", reports_sha256, report_id, pdf_sha256]` in compact UTF-8 JSON |
| `report_view_id` | `rv-` and 32 hex digits of `["medextract-report-view-v1", source_report_group_id, recipe_id, recipe_revision, dpi, requested_tier]`. It has one value for all pages of a report in one bundle. |
| `source` | PDF path, PDF SHA-256, page size in points, and the visible label, normalized label and coordinate sidecar digests |
| `raster` | Clean PDFium BGR digest rule, digest, measured size and DPI |
| `image`, `recipe` | JPEG path, digest, size, recipe parameters, requested and resolved tier, seed and NumPy seed |
| `stages` | The applied warps in order. Matrices use the edge frame, together with each canvas. |
| `page_region`, `rows[].region`, `rows[].cells` | Projected polygons with `geometry_state`, `clipped_stages` and `empty_reason` |

Rows join the coordinate sidecar to the visible label by `result_index`, then to the normalized label by
`observation_id`. LOINC has to agree across all three sources, but it never selects a row. Each record keeps every
source row on its page, including fully clipped rows.

| Layer | Values |
| --- | --- |
| `geometry_state` | `complete` (no clip), `partial` (clipped and nonempty), `outside` (`empty_reason: outside_canvas`) and `degenerate` (`degenerate_polygon`, a sliver the cell kernel rejects after float conversion) |
| `content` | `printed` or `blank`, taken from the visible label text |
| `result_kind` | The kind of the normalized observation, for example `quantity` or `absent` |
| `legibility` | `not_assessed`. This version does not measure ink, blur or occlusion. |
| `scoring_eligible` | Policy `conservative-complete-cells-v1`. A row is eligible when both its name and value cells are `complete` and `printed`. |

## Coordinate rules

PDF coordinates use top-left points, and the frame is PDFium's `page.get_size()`. Image coordinates use continuous
top-left pixel edges, so the first pixel center is at (0.5, 0.5). The clean raster size equals
`ceil(points × dpi/72)` on each axis, the size pypdfium2 renders. The `pdf_to_image` matrix scales by the
measured size and then applies the stages in order. The edge-frame matrix of each stage is `T(+0.5)·M·T(−0.5)` of
the OpenCV matrix in the operation trace. Each polygon is clipped to every stage canvas, so an area that an earlier
crop removes stays removed even when a later warp moves it back into the frame. Vertex order follows the projection
kernel, with consecutive duplicates removed. Projection records use exact rational arithmetic on the recorded stage
matrices, and readback requires byte-identical `projection.jsonl` and type-exact metadata. Rebuilding the edge-frame
stages and `pdf_to_image` from the operation trace uses NumPy matrix products, whose rounding depends on the BLAS and
FMA build. Structural readback therefore accepts those float entries within a relative 1e-12 or absolute 1e-9
tolerance. Strict replay requires exact equality on the pinned runtime. [OpenCV geometric transforms](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) ·
[pypdfium2 page rendering](https://pypdfium2.readthedocs.io/en/stable/python_api.html)

## Readback receipt

`validate_capture_views.py` reports four checks.

| Check | Proof |
| --- | --- |
| `source_integrity` | Native schema-v3 validation and the source snapshot |
| `artifact_integrity` | Canonical JSON with no duplicate keys. Bundle inventory of exactly the expected regular files, with no links. Image paths are `images/<view_id>.jpg`. One record for each source page in canonical order, with exact source bindings and recomputed `view_id` and seed. Decoded JPEG format, mode and size, and the PDFium page size. |
| `registered_geometry` | Stages rebuilt from the operation trace, the allowed stage order for the recipe, the raster size rule, `pdf_to_image`, and every projection record and its metadata bindings when `--projection` is given |
| `raster_replay` | `unavailable` with reason `not_requested` by default. With `--verify-raster`, the command checks the recorded runtime pins (Python, machine, PDFium, packages, Pillow JPEG, OpenCV threads and build) and the capture implementation hashes. It then rerenders each retained PDF page, compares the raster digest, reruns the recipe, and requires identical JPEG bytes, size, tier, seed, operation trace and stages. |

The receipt also reports `projection_claims`, which is the raster-replay status that the projection's producer
recorded and whether the projection implementation hashes match the current source. Those claims are provenance.
Only the receipt's own `raster_replay` check proves replay. The snapshot taken before a receipt or publication also
rebinds `coverage_report.json`.

Strict replay compares regenerated bytes, so it does not require the capture implementation files to be identical to
the hashes recorded in the bundle. When they differ, the receipt lists the files in
`replay_implementation.differing_paths` and still requires identical JPEG bytes, traces and stages. A replay that
fails while files differ names them in its reason. For an exact implementation match, replay the bundle on the
commit that produced it.

The command exits 0 on a pass and 1 when any check fails. It exits 2 when a required check is unavailable, for
example `runtime_mismatch:pdfium` or `implementation_mismatch:<path>`. A same-size substituted or shifted JPEG with
refreshed digests passes the structural checks, because the declared bytes are internally consistent. Only
`--verify-raster` can reject it. Same-runtime byte replay is the only replay policy in this version. Capture-v1 runtime
receipts do not record the NumPy BLAS build. A replay on a host with the same pinned packages but another BLAS build
can therefore fail on stage-matrix rounding even when the JPEG bytes match. Projection and scoring outputs must be
new directories outside the source dataset and every input bundle. A missing input directory is a usage error with
exit status 2.

## Scoring package

`prepare_capture_scoring.py` validates each view, then writes the following files.

- `manifest.jsonl` is the E3 reference. Its `view_id` is the `report_view_id`, `pair_id` is the
  `source_report_group_id` and `condition` is the view label. Cells map as follows. A complete printed cell becomes
  `visible`. An empty cell with surviving area, whether complete or partial, becomes `blank`. A partial printed cell
  becomes `clipped` and keeps its surviving polygon. An outside or degenerate cell becomes `clipped` with no polygon,
  and a missing layout cell becomes `absent`. A `flag` cell becomes a typed distractor. Under this policy, text
  emitted in a partial printed cell counts in E3 `fabricated_fields` under `clipped`. That keeps truncated-text reads
  separate from literal errors but does not credit them.
- `inputs/inputs.jsonl` and `inputs/images/` are the only image-only inputs for `scripts/run_ocr_evaluation.py`. The
  runner treats that folder as its whole input root, so no answer file lives there. Image names are opaque hashes of
  the report view and page, so they reveal neither the recipe nor the condition. Pages follow manifest order.
- `crosswalk.jsonl` maps each E3 page to its capture `view_id`, input image path, image digest and size, and its
  capture record, projection record and coordinate sidecar digests.
- `protocol.json` pins the manifest digest. With two views it declares `paired_conditions`.
- `metadata.json` records the validation receipts and file digests.

Two views must come from the same dataset and from capture bundles with different settings (recipe, revision, DPI
or requested tier), so that their report views differ. They must also agree on every report group, page and
`(result_index, observation_id, loinc)` row. A row is tuple-eligible only when its name and value cells are complete
and printed. A page-qualified capture `view_id` would split one
multipage report condition into several E3 views, which the paired scorer refuses.
