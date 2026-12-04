# Capture recipes for schema-v3 PDFs

Use a retained synthetic PDF dataset that passes schema-v3 validation. Generate one capture recipe per output directory.

```sh
python scripts/capture_report_views.py --dataset v3-us-repeats --output viewed-clean \
  --capture-recipe clean-v2 --dpi 144
python scripts/capture_report_views.py --dataset v3-us-repeats --output viewed-photocopy \
  --capture-recipe photocopy-v1 --dpi 144
python scripts/capture_report_views.py --dataset v3-us-repeats --output viewed-camera \
  --capture-recipe camera-v1 --capture-tier 2 --dpi 137
```

The capture command runs native source validation before writing. It publishes one JPEG per PDF page and stores an ordered `captures.jsonl` with a versioned `metadata.json` receipt. Use a new or empty destination. The numbered PDF pages, labels and coordinate files in the input dataset are the source of record. The original v2 generator and paired benchmark use their own CLI paths.

| Recipe | Processing | Geometry |
| --- | --- | --- |
| `clean-v2` | PDFium raster and one JPEG encode at quality 85 | Same canvas |
| `photocopy-v1` | Grayscale, downsample, blur, restore size, tonal gradient, noise and JPEG | Same canvas |
| `camera-v1` | Seeded camera tier with recorded perspective, rotation, tonal and image-quality steps | Ordered warps and canvas clips |
| `camera-v2` (opt-in) | Same as camera-v1 except Gaussian noise. Noise is drawn as float32 from PCG64 seeded by `SeedSequence([numpy_seed, 1])`, which is about three times faster for that step. Given the same per-view seed, it resolves the same tier, NumPy seed and warps as camera-v1, with different noise pixels. | Ordered warps and canvas clips |

The camera recipes accept 0 through 4 or `mixed`. Mixed is the camera default and uses weights 5%, 20%, 35%, 25%, and 15%. Per-page records distinguish the requested run tier from the applied tier. Tier 0 is the camera recipe's compression-only control. Blur and motion parameters use raster pixels. For a resolution comparison, render the same PDFs at each DPI and preserve the full results.

## Read the receipt

Each view records its report, case, episode and page identity and the profile and layout from the PDF, where present. It binds the retained PDF and label digests, the clean decoded raster, the emitted JPEG, dimensions, the recipe revision and the ordered operations. The PDF is the authoritative input for these captures. The run receipt includes package/runtime identifiers, capture implementation hashes, the source metadata and manifest digests, and a digest of the capture manifest.

The clean raster digest uses the compact UTF-8 JSON array `["medextract-raster-v1",width,height,"BGR"]`, a newline, and the contiguous 8-bit BGR pixel bytes in row-major order. The seed uses the first eight bytes of the SHA-256 of compact UTF-8 JSON of `[dataset_seed,report_id,page,view_id,recipe_revision]`. Its hexadecimal representation avoids numeric precision loss in JSON consumers.

`geometry_stages` lists the applied geometric warps in order, with their canvas and clipping box. The stages and `pdf_to_image` use continuous pixel-edge coordinates from the top left. OpenCV's original matrices use the pixel-center convention and are recorded in the operation trace. The composed matrix applies to surviving points. Keep the intermediate clip regions when projecting a polygon through more than one warp. [OpenCV transforms](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) · [PDFium renderer](https://pypdfium2.readthedocs.io/en/stable/python_api.html)

The same-runtime replay exercise compares freshly generated bundles byte for byte. [Capture geometry](capture-geometry.md) describes the detached per-cell projections, retained-bundle readback, strict `--verify-raster` replay and E3 scoring packages. These recipes simulate capture conditions on synthetic pages. [Frozen paired study](paired-photocopy.md)
