# Terminology and data provenance

The demo contains 32 quantitative laboratory observations. For each LOINC code, the bundled catalog records its property, scale, official example UCUM units and the official names available to the generator. The terms and units come from *LOINC Complete 2.82*. All 32 identifiers were also checked against release 2.83 and were active. The numeric envelopes in the demo and the sampling rules in Python are simulation inputs. They establish no laboratory reference interval. [LOINC 2.82 release notes](https://loinc.org/kb/release-notes-archive/2.82) · [Bundled catalog](scripts/lib/resources/loinc_2_82.json) · [Numeric fixtures](src/paddle_ocr/dictionaries/data/reference_ranges.json)

## Names, units and credits

The default `routine-es` style uses a project-authored lookup of 32 Spanish print names. In the visible labels, `test_name` is the literal title on the page. In the normalized labels, the same code retains the catalog term selected for that observation. For example, `785-6` prints as `Hemoglobina corpuscular media (HCM)` while `718-7` prints as `Hemoglobina`. The local print names are distinct from the official LOINC names and translations. [Spanish print-name lookup](scripts/lib/resources/routine_es_names.json)

In the catalog, English labels are whole values from `SHORTNAME`, `LONG_COMMON_NAME` or `DisplayName` in `LoincTable/Loinc.csv`. Spanish labels are whole values from `SHORTNAME`, `LONG_COMMON_NAME` or `LinguisticVariantDisplayName`, or a fully specified name composed of the six official axes in order. Those axes are component, property, time aspect, system, scale and method. An empty method retains its position. The builder screens for names shared by different codes and skips entries with an external copyright notice or link. The catalog records a SHA-256 digest for each of the four input tables. [Release builder](standalone_release/build_source_release.py)

The 2.82 release's `LinguisticVariants.csv` credits the following producers for the three Spanish source files. [Official translation directory](https://loinc.org/international/)

| Source file | Translation producer |
|---|---|
| `esES12LinguisticVariant.csv` (Spain) | the Clinical Laboratory Committee of SERVICIO EXTREMEÑO DE SALUD, with the support of IQVIA |
| `esMX28LinguisticVariant.csv` (Mexico) | Manuel Aragonés. Deep Dive Data Science. |
| `esAR7LinguisticVariant.csv` (Argentina) | Conceptum Medical Terminology Center |

The Python source carries the MIT license. The original LOINC short notice and the complete license supplied with release 2.82 accompany this package. Keep codes with their corresponding official display names when redistributing the catalog. Make the notices accessible on the download page, including any separate release-asset page. The bundled license gives the conditions for incorporating or distributing LOINC content. [Code license](LICENSE) · [LOINC short notice](LOINC_short_license.txt) · [Bundled LOINC license](licenses/LoincLicense_5.8.txt) · [Upstream license](https://loinc.org/license/)

Unit strings come from the LOINC example UCUM field. Section G of the bundled license credits the UCUM table and codes to Regenstrief Institute, Inc. and the UCUM Organization. The upstream UCUM license covers the units specification and includes its warranty terms. [UCUM license](https://ucum.org/license)

## Build a custom vocabulary

The bundled demo runs offline as supplied. To rebuild the catalog, obtain *LOINC Complete 2.82* using your LOINC account. These commands assume you extracted it next to the project in `../Loinc_2.82`. The importer verifies all four source tables against the pinned digests. A new upstream version requires a reviewed importer update. [LOINC downloads and archive](https://loinc.org/downloads/)

Use a separate copy of the project, since the importer replaces that copy's runtime catalog. Create `custom-inputs` with `reference_ranges.json`, `loinc_metadata.json` and `panel_definitions.json`. The bundled data directory provides a working example. Each numeric entry needs its LOINC code, synthetic minimum and maximum, and a compatible unit from the official record. The metadata file can contain `{}` and the panel file can contain `{"panels": []}`. Check the current status of each added code. [Demo data directory](src/paddle_ocr/dictionaries/data/)

Use a unit admitted for that code in the pinned catalog. The generator accepts explicitly supported spelling equivalents and preserves the submitted numeric bounds. It reports a code-specific error for unsupported entries. Choose a printable interval or correct the code and unit in the input pack before rerunning generation. [Numeric precision and validation](docs/usage.md#inspect-results-and-flags)

```sh
python -m scripts.lib.build_terminology --release ../Loinc_2.82 --ranges custom-inputs/reference_ranges.json
python generate_complete_synthetic.py --data-dir custom-inputs --count 8 --workers 1 --output custom-run
python scripts/validate_synthetic_dataset.py --dataset custom-run --data-dir custom-inputs --expected-count 8 --verify-source
```

The local importer can compose additional descriptive labels from translated axes. The distribution builder retains whole official display names or fully specified names for the demo. Review any added codes, labels, attribution and third-party terms before redistributing a custom index. For a custom binary result, the generator also requires a code-specific policy entry based on a published general answer list containing both Positive and Negative. The demo ships with an empty binary allowlist. [LOINC answer files](https://loinc.org/kb/accessory-files/answer-file/)

## Compile a portable local pack

Use the same three custom input files with the licensed LOINC Complete 2.82 release. The compiler checks the pinned release tables, exports code-bound names and six LOINC axes, and resolves the current simulation rules before publishing a directory. It preserves the bundled catalog and its default CLI. No network access is required after obtaining the release files.

```sh
python -m scripts.lib.build_terminology --release ../Loinc_2.82 --data-dir custom-inputs --output-pack my-pack
python generate_complete_synthetic.py --terminology-pack my-pack --count 8 --output pack-run
python scripts/validate_synthetic_dataset.py --dataset pack-run --terminology-pack my-pack --expected-count 8 --verify-source
```

Each admission receipt records exact file digests, terminology release and policy, and a sorted decision for every requested code. Decimal bounds are written as strings so the receipt preserves the supplied precision. Example UCUM units are matched against the applicable pinned code after supported spelling normalization. The retained official display is provenance. Generated names come from the collision-screened display list. Joint numeric constraints are checked before publication.

Supply `--exclusions path.json` at compile time to exclude a recognized requested code with a stated reason. The file is an object such as `{"6690-2":"Outside the intended synthetic cohort"}`. Unknown or unresolved official terms and malformed input still fail. Review the decision list before generating. Compile with `--include-heuristic-numerics` to use the extended simulation policy, which is then part of the pack identity.

The exact pack is required for validation and can be moved to another directory. The run records its manifest digest and a copy of the receipt. A manifest proves consistency against those bytes. Authenticating a pack obtained from a third party requires a separately trusted digest and provenance. The pack includes LOINC notices and source-derived terms. Review redistribution terms and any translation or third-party rights before sharing a local pack. [LOINC license](https://loinc.org/kb/license)

## Compile the reviewed routine pack

`--profile routine` compiles the reviewed allowlist in `scripts/lib/resources/routine_pack_allowlist.json` instead
of a custom input directory:

```sh
python -m scripts.lib.build_terminology --release ../Loinc_2.82 --profile routine --output-pack routine-pack
```

Each entry is checked against the pinned 2.82 table, and the answer-list files are pinned too. An entry is checked
for:

- its six axes;
- its official `LONG_COMMON_NAME`, copied from the same LOINC 2.82 record as the code;
- its status, which must be active, and whether it is an order-only term;
- whether its unit matches the term's property, and whether it is one of the term's example units;
- its aliases and their rights;
- any third-party permission and its expiry;
- answer-list membership;
- its calculation.

Conflicts stop the build, and outdated entries are quarantined with a reason. The pack adds
`measurement_policies.json` (one reviewed record per admitted code, plus every exclusion) and `coverage.json`, and the
loader checks both against the resolved decisions. Glucose by mass concentration (`2345-7`) and by substance
concentration (`14749-6`) remain different codes. No unit is ever converted. The envelopes and display thresholds are
project-authored synthetic values pending laboratory review. They are not reference intervals.

## Published inputs to the coherent report model

The coherent report model adapts selected blood urea nitrogen reference limits from Table 4 of Qingquan Liu, Yiru Wang, Zhi Chen, Xiaolin Guo and Yongman Lv, “Age- and sex-specific reference intervals for blood urea nitrogen in Chinese general population,” *Scientific Reports* 11, 10058 (2021), CC BY 4.0. The model takes the widest limits across the contributing age groups within each sex and converts mmol/L to mg/dL. It uses ages 20–29 as a proxy for ages 18–19 and includes the paper's 70-and-older values in the synthetic 60–79 band. The adapted limits are inputs for fictional reports. [Original article](https://doi.org/10.1038/s41598-021-89565-x) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Model inputs and citations](scripts/lib/resources/routine_panel_models.json)

## Rebuild the demo archive

From the unmodified project with the licensed 2.82 release in the location above, run the allowlist-based builder. The ZIP contains the source, demo catalog, fixtures, examples, notices and a file-level checksum manifest.

```sh
python standalone_release/build_source_release.py --loinc-release ../Loinc_2.82 --output dist/medextract-lab-generator-source.zip
```

Then check the archive. The release audit compares every ZIP member with the source ledger and writes a version-2 receipt. The platform gate runs the whole recipient workflow on the extracted archive and writes one receipt for the platform. [Build twice, audit and gate](CONTRIBUTING.md#source-archives) · [Gate steps and receipts](docs/benchmarks/reproducibility.md)
