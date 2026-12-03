# Evaluation split policy v1

The split planner assigns complete related report groups to `train`, `val`, or `test`. It supports every schema-v3 PDF scenario: the glucose preview (including corrected issues), `glucose-absent-repeat-v1`, `coherent-routine-v1` and `coherent-previous-v1`. A run generated with `--report-profile` or `--template-family` records its locale profile, layout family, layout ID and revision on every report, and the planner uses them for holdouts and coverage. An unprofiled preview run has none of these fields. The planner binds whole-PDF digests; it does not read capture views or per-page raster digests.

One plan can cover one dataset or several. A dataset holds a single locale profile and layout, so locale and layout holdouts need a [multi-dataset plan](#plan-several-datasets-together).

## Build a split from audited PDFs

Create `policy.json` with the following default policy or use `{"schema_version": 1}` to select these defaults.

```json
{
  "schema_version": 1,
  "fractions": {"train": 80, "val": 10, "test": 10},
  "min_groups": {"train": 1, "val": 1, "test": 10},
  "min_primary_groups": 10,
  "holdouts": [],
  "joint_holdout": false
}
```

An optional `min_stratum_groups` sets the [stratum minimum](#stratum-denominators-split_stratajson); the default policy leaves it out.

```sh
python scripts/audit_evaluation_artifacts.py dataset --dataset v3-pdf-run \
  --expected-count 121 --pdf-oracle poppler > e1-audit.json
python scripts/build_evaluation_splits.py --dataset v3-pdf-run \
  --policy policy.json --output v3-splits --seed 173 --audit-receipt e1-audit.json
```

Use the number of issued PDFs for `--expected-count`. With `--include-correction`, the generator issues one more report than its `--count` argument. Omit `--audit-receipt` to run the independent Poppler audit during planning. With a saved E1 receipt, the planner verifies its schema, coverage, and exact manifest and metadata hashes. It also runs native v3 validation to verify artifact bytes and the typed observations and correction lineage. The planner checks the exact label bytes it reads against the manifest and rechecks the managed artifact inventory and hashes before publication. Keep the input dataset immutable while issuing or consuming a split and revalidate it at consumption.

## Grouping and allocation

Each group is the transitive closure of its shared keys. Report and predecessor IDs are scoped to the source run. Case, episode, specimen, observation, source-document and view-pair IDs use their declared identity namespace. Exact PDF and raster hashes and exact targets can join reports across namespaces, with each type in a separate key space. The preview checks whole-PDF identity. The lower-level record interface supports supplied raster hashes and explicit pair IDs.

`coherent-previous-v1` prints the previous visit beside each current result. The observation and specimen IDs of that visit (`previous_results` in the normalized label) are hard keys of their report, in the same identity namespace. They are context, never targets: they add no rows, and the targets and row counts cover the current results only. Plans of that scenario made before Day 17 had a different planning-input hash; no frozen split of it exists.

The visible target is the ordered D2 extraction answer. The semantic target is the ordered list of LOINC codes and typed result values without occurrence IDs. Both hashes use canonical JSON key ordering, so JSON formatting and source paths have no effect. Literal text, decimal precision, comparator, units, repeated rows and reading order remain significant in their respective targets. A single matching row only contributes to overlap statistics.

The planner reserves entire test and validation components, then assigns unreserved components largest first. It uses the report-count shortfall against the requested fractions, protects minimum group counts as capacity runs out, and breaks equal-size component ties with a stable hash of the seed and group identity. The requested fractions are integer percentages of eligible report issues. Whole groups can produce a large deviation from the requested percentages. Every requested split needs at least one group, even when its explicit minimum is zero. Set a fraction and minimum to zero to omit a split.

The default `largest-component-first-v1` uses the requested fractions throughout. Set `"allocation": "largest-component-first-v2"` to rebalance after forced reservations. When a split's reserved count exceeds its proportional share, the planner keeps those reports there and redistributes the remaining target capacity in proportion to the other splits' weights. It repeats this adjustment if another reservation then exceeds its share. Minimum component counts and whole-group placement still apply. The selected algorithm is recorded in the split receipt.

## Dedicated holdouts

A rule has `split` (`test` or `val`), `by` (`alias`, `family`, or `profile`), and nonempty `values`. Each value defines a primary slice with its own `min_primary_groups` requirement. A component reserved for both test and validation is quarantined. Reports tied to a primary match through lineage or content are included with that group. The receipt gives primary and co-held report and row counts.

Alias matching uses NFKC, case folding and whitespace folding. A second fingerprint removes combining marks and treats punctuation as separators. A fingerprint-only match outside an appropriate reserved component is quarantined to protect the alias holdout. Unit and result strings retain their literal form. Layout-family holdouts apply across revisions and profiles. For a layout-only holdout, each declared profile needs a different family in development. Set `joint_holdout` to `true` when intentionally holding both family and profile together.

The glucose preview prints the alias `Glucosa` on every report. Holding it out leaves no development reports under the default fractions and produces an insufficiency receipt. Family or profile holdouts on an unprofiled run produce an unavailable-metadata diagnostic. A profiled dataset has one profile and one family, so holding out its own profile or family reserves every report; that needs a multi-dataset plan.

## Plan several datasets together

Repeat `--dataset` to plan several audited datasets in one split, for example one cohort rendered in several locales and layouts. Give one `--audit-receipt` per dataset, in the same order, or none, in which case the planner audits every dataset itself.

```sh
python scripts/build_evaluation_splits.py \
  --dataset cohort-es-ES-sectioned --dataset cohort-es-ES-stacked \
  --dataset cohort-en-US-sectioned --dataset cohort-en-US-stacked \
  --audit-receipt e1-es-sectioned.json --audit-receipt e1-es-stacked.json \
  --audit-receipt e1-us-sectioned.json --audit-receipt e1-us-stacked.json \
  --policy policy.json --output cohort-splits --seed 173
```

Each dataset keeps its own source scope for report IDs, and its case namespace stays the identity namespace. The planner refuses a dataset listed twice and two datasets with the same namespace, seed, scenario, number format (`european`) and presentation.

- **Linkage.** Every locale and layout rendering of one cohort (the same case namespace and seed) shares its case, episode, specimen and observation IDs. All renderings of a case therefore form one component and land in one partition.
- **Unrelated cohorts.** A different case namespace never shares an identity key. Neither does another of the current scenarios in the same namespace and seed, because each scenario derives its own IDs. Exact content still joins across namespaces. The same PDF bytes, visible target or normalized target are one component wherever they occur. For example, every absent-only issue of `glucose-absent-repeat-v1` prints the same target, so that cohort is a single component.
- **Output.** The assignment has `split_assignment_schema_version: 2`. It has `sources` in place of `source`: one `{"dataset", "metadata_sha256", "reports_sha256"}` entry per dataset, in command-line order. Each assignment row also carries its `dataset` index.
- **Receipt.** The receipt has `split_receipt_schema_version: 2` and the same `sources`. `dataset_checks` gives each dataset's E1 audit digest and native checks. `coheld_components` lists every component that a holdout reserves although it also holds reports outside the held slice. Quarantined rows carry their `dataset` index too.
- **One dataset.** A single `--dataset` keeps schema 1 and produces the same bytes as before.

### Shared-cohort holdouts are unavailable

A locale or layout holdout on a shared cohort reserves a case's held rendering together with all its other renderings. Every component is therefore co-held, and train is left empty. That is the correct leakage-free outcome, and the plan is not eligible. Besides the `insufficient_components` findings, the receipt gives a `coheld_linked_components` diagnostic per holdout, which names the co-held components and their co-held report count. No policy option changes this.

### Disjoint cohorts plus a shared control

To evaluate a held-out locale, generate a separate case namespace (with its own seed) for each profile. Add a small control cohort in its own namespace, rendered in every profile. Then plan all of them together with the profile holdout:

- Every report of the held profile goes to the holdout partition.
- Each control case is co-held there with its other renderings and is listed in `coheld_components`.
- The other profiles' own cohorts remain for development.

The receipt's `holdouts` entry counts the co-held control reports.

With `largest-component-first-v1` and 80/10/10, a large test holdout can starve validation. One scale run put 560 reports in test, 999 in train and one in validation. Set the test fraction to at least the held share, such as 54/10/36 for that run, or select `largest-component-first-v2`. Check validation and test availability in `split_strata.json` in either case.

### Packaging

The v3 packager reads single-dataset plans only. It refuses a schema-2 assignment with "Packaging supports single-dataset split plans only", before it writes any output. Multi-dataset plans serve evaluation and its receipts.

## Read the output

An eligible split publishes `evaluation_splits.json`, `split_receipt.json` and [`split_strata.json`](#stratum-denominators-split_stratajson) together in a new or empty directory. The assignment contains source hashes, canonical input and policy hashes, seed, and each scoped report ID, group ID and partition. The receipt carries the SHA-256 of the exact assignment bytes. Group IDs hash their sorted scoped report identities. The canonical planning-input hash is order-independent. The raw manifest hash preserves the original input byte identity. For an in-process audit, the E1 hash covers its canonical JSON. For a saved audit, it covers the file bytes.

The receipt measures hard crossings, dedicated holdout crossings, ordinary family/profile overlap, repeated tuples, train-visible aliases, code coverage and realized split sizes. Counts distinguish printed rows, unique observations and independent groups. Each retained PDF issue counts as one view, with page counts separate. Treat `quarantine` as excluded from fitting and evaluation. `val` is the planner's validation partition name.

An infeasible policy exits 2 and publishes only a diagnostic `split_receipt.json`. Invalid source or policy input exits 2 before publication. The [v3 packager](../usage.md#package-a-frozen-v3-split) consumes the exact assignment and its sibling receipt. Use `train` for fitting, `val` for decisions and `test` for the declared confirmatory evaluation.

## Verify a plan independently: `crossing_receipt.json`

```sh
python scripts/verify_evaluation_splits.py --dataset DS1 [--dataset DS2 ...] \
  --splits PLAN/evaluation_splits.json --policy POLICY.json [--package PACKAGE] --output crossing_receipt.json
```

`verify_evaluation_splits.py` is a second implementation of this contract. It uses the standard library and never
imports the planner or the packager.

- **What it re-derives.** From the manifests, labels (including `previous_results`) and PDF bytes, it re-derives every
  hard relation. It computes its own components and checks that each component sits in exactly one partition, that
  the plan's groups equal the components, and that every policy holdout is honoured.
- **Packages.** With `--package` (single-dataset plans), it checks every SFT, DPO and GRPO record's images against
  the report's partition. It also hashes page images, so the same image bytes may not appear under two partitions.
- **Exit codes.**
  - **0:** every check passed.
  - **1:** a crossing or failed check is recorded in the receipt.
  - **2:** the inputs could not be verified. No receipt is written, but a receipt that an earlier run left at the
    `--output` path stays in place, so always check the exit code before reading the receipt.
- **Where the receipt goes.** It refuses to write its receipt inside any `--dataset` root, which includes the v3
  packager's default output `DATASET/training`, inside the package, or over any input file, the plan's
  `split_receipt.json` and `split_strata.json` included. Write it next to the plan or in its own directory.

## Stratum denominators: `split_strata.json`

Every eligible plan, with one dataset or several, also publishes `split_strata.json`. For each partition (`train`, `val`, `test` and `quarantine`) and each stratum, it counts the independent `components` (lineage groups), the `reports` and the printed target `rows`. The strata are the values of five axes: `report_profile`, `template_family_id`, `layout_id`, `scenario` and `result_kind`.

- **Components, not reports.** All renderings of one case are one component, so a case rendered four times counts once in every stratum its renderings share. A report without a profile, family or layout is not counted on that axis.
- **Co-held components.** A co-held component counts toward the strata of every profile, family and layout it is rendered in. A shared control co-held by an `es-MX` holdout therefore also shows up in the `es-ES` and `en-US` `test` strata. Read availability together with `coheld_components` in the receipt.
- **Layouts.** `layout_id` pools every `layout_revision` of a layout into one stratum.
- **Result kind.** Each row's kind (`quantity`, `censored`, `absent`, and so on) comes from the normalized labels. A report and its component count once for each kind they print, and `rows` counts the rows of that kind.
- **Availability.** For `val` and `test`, `availability[split][axis][value]` gives `available`, `components`, `minimum` and `reason`, for every value seen anywhere in the plan. A stratum is available when the partition holds at least the minimum number of its components. Otherwise the reason is `no_components` or `insufficient_components`.
- **Minimum.** The optional policy key `min_stratum_groups`, a positive integer, sets the minimum. Without it the minimum is 10, and the normalized policy, its digest and the receipt are unchanged. When given, the key becomes part of the normalized policy and its digest, and the packager's replay accepts it.
- **Binding.** The file carries `source` (or `sources`), `seed`, `input_sha256`, `policy_sha256`, `assignment_sha256` and `split_receipt_sha256`. The receipt does not refer to it, so the receipt and the packager's frozen-replay check are unchanged. Result kinds are read beside the planning input, so the input hash does not change either. An ineligible plan publishes no strata file.
