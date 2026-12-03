# Original reader challenge

Generate two fictional five-page Spanish reports and three paired JPEG views per page.

```sh
python scripts/generate_reader_challenge.py --output /tmp/reader-challenge
python scripts/score_reader_challenge.py --pack /tmp/reader-challenge \
  --run /tmp/core-run --output /tmp/reader-challenge-score
```

The scorer reads saved extraction results. Each `predictions/<task-id>.json.gz` carries the task from `tasks.jsonl`, an observed input SHA-256, an extraction state, and the Core `predictions.json` payload. The evaluation runner should receive only the input tasks and asset bytes. The scorer loads the answer keys independently. It can also read untouched normalized workflow rows in an optional `normalized_rows` field. No review or export decision is implied.

Cedro is the development document. Almez is a separately authored holdout document in a different report group. Keep every PDF page and JPEG derived from the same document in its own group. The holdout changes analytes, values, page positions and the order of historical dates. Its layout shares design conventions with Cedro. The original source documents are synthetic and local. The fictional values and reference intervals have no clinical use.

Each row key binds a local name, printed value, unit, optional alternate representation, dated history, and note to its source cell. Two observations with the same visible name occupy different rows. Equivalent representations share the observation identity, and historical observations have distinct dated identities. The score checks numeric values and every participating token's source placement. It reports separately the absence of an extraction, unsafe proposals on unconfirmed pages, explicit status, printed flags, typography, and available normalized evidence. Unassessed typography and computed interpretation remain visible in the counts.

PDF replay uses actual page raster dimensions. Camera replay uses the ordered projection stages and inverse clipping. JPEGs of an isolated continuation page have no trusted prior table. A PDF continuation can supply that context. The fixture uses the registered `clean-v2`, `photocopy-v1`, and `camera-v2` capture recipes and a challenge-specific answer key. Existing schema-v3 data and capture bundle routes keep their formats. JPEG bytes were checked for repeatability on the same runtime.
