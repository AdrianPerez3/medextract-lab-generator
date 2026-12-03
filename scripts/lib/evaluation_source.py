"""Read and bind the audited v3 PDF source shared by planning and packaging."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from ..audit_evaluation_artifacts import _object
from .dataset_integrity import _checked_json, _dataset_entry
from .dataset_integrity_v3 import check_pdf_run
from .dataset_output import file_sha256
from .evaluation_splits import LinkedVisitRecord, SplitRecord, SplitRow, content_sha256
from .observations import join_visible_observations, observation_to_json, parse_observation_v3
from .training_answer import project_v3_training_answer


_ARTIFACT_DIRS = ("pdfs", "coordinates", "ground_truth", "normalized_ground_truth")
_RESERVED = frozenset((*_ARTIFACT_DIRS, "images", "sft_train.jsonl", "dpo_train.jsonl",
                       "grpo_train.jsonl", "pdf_headings.jsonl"))
_PROFILE_FIELDS = ("report_profile", "template_family_id", "layout_id", "layout_revision")


def checked_labels(root, record, field):
    relative = record[field]
    return _checked_json(_dataset_entry(root, relative), relative, record["sha256"])


def _split_records(root, records, meta):
    scope_fields = [meta[key] for key in ("case_namespace", "seed", "scenario", "european")]
    legacy_scope = content_sha256(scope_fields)
    for record in records:
        scope = legacy_scope
        presentation = {}
        if "report_profile" in record:
            presentation = {key: record[key] for key in _PROFILE_FIELDS}
            scope = content_sha256([*scope_fields, *presentation.values()])
            presentation["layout_revision"] = str(presentation["layout_revision"])
        visible = checked_labels(root, record, "ground_truth")
        normalized = checked_labels(root, record, "normalized_ground_truth")
        observed = [parse_observation_v3(row) for row in normalized["results"]]
        ordered = join_visible_observations(visible["results"], observed)
        printed = project_v3_training_answer(visible)
        semantic = [[item.loinc, observation_to_json(item)["result"]] for item in ordered]
        rows = tuple(SplitRow(item.observation_id, item.specimen_id, item.loinc,
                              row["test_name"], row["unit"], row["value"])
                     for row, item in zip(printed["results"], ordered, strict=True))
        # The earlier visit printed beside the targets links its report; it never becomes a target or a row.
        visits = {}
        if previous := normalized.get("previous_results"):
            visits["previous_observations"] = tuple(
                (item.observation_id, item.specimen_id) for item in map(parse_observation_v3, previous))
        kind = LinkedVisitRecord if visits else SplitRecord
        yield kind(scope, record["report_id"], record["case_id"], record["episode_id"], rows,
                   content_sha256(printed), content_sha256(semantic), record["pages"],
                   identity_scope=meta["case_namespace"], replaces_report_id=record.get("replaces_report_id"),
                   pdf_sha256=record["sha256"][record["pdf"]], **presentation, **visits)


def combined_split_records(sources):
    """Split records of several bound datasets, each record in its own dataset's source scope.

    The identity scope stays each dataset's case namespace, so every rendering of one cohort links across datasets
    and unrelated namespaces never share an identity key. Returns the records and each record key's dataset index
    (the position in ``sources``). Two datasets cannot share a source scope: that is the same namespace, seed,
    scenario, number format and presentation listed twice.
    """
    records, owners = [], {}
    for index, source in enumerate(sources):
        for record in source.split_records():
            owner = owners.setdefault(record.source_scope, index)
            if owner != index:
                raise ValueError(f"Datasets {owner} and {index} share a source scope: the same case namespace, "
                                 "seed, scenario, number format and presentation are listed twice")
            records.append(record)
    return records, {record.key: owners[record.source_scope] for record in records}


def _inside(path, directory):
    ancestor = Path(*path.parts[:len(directory.parts)])
    return path.is_relative_to(directory) or (
        directory.exists() and ancestor.exists() and ancestor.samefile(directory))


def _verify_snapshot(root, manifest, source):
    if any(file_sha256(_dataset_entry(root, name)) != source[key] for name, key in (
            ("metadata.json", "metadata_sha256"), ("reports.jsonl", "reports_sha256"))):
        raise ValueError("Dataset manifest or metadata changed while planning")
    directories = {name: _dataset_entry(root, name, directory=True) for name in _ARTIFACT_DIRS}
    expected = {name: set() for name in _ARTIFACT_DIRS}
    for record in map(_object, BytesIO(manifest)):
        for relative, digest in record["sha256"].items():
            directory, name = relative.split("/", 1)
            expected[directory].add(name)
            if file_sha256(_dataset_entry(root, relative)) != digest:
                raise ValueError(f"Dataset artifact changed while planning: {relative}")
    for directory, names in expected.items():
        if {path.name for path in directories[directory].iterdir()} != names:
            raise ValueError(f"Dataset artifact inventory changed while planning: {directory}")


def output_destination(root, output):
    destination = output.parent.resolve() / output.name
    depth = len(root.parts)
    if ((destination.exists() and destination.samefile(root))
            or any(_inside(destination, (root / name).resolve()) for name in _ARTIFACT_DIRS)):
        raise ValueError("Output cannot replace the dataset or sit inside an artifact directory")
    if len(destination.parts) > depth and _inside(destination, root):
        if destination.parts[depth].casefold() in _RESERVED:
            raise ValueError("Output cannot create a reserved schema-v3 artifact")
    return destination


@dataclass(frozen=True)
class PdfSplitSource:
    root: Path
    meta: dict
    manifest: bytes
    source: dict

    @classmethod
    def read(cls, dataset: Path):
        root = dataset.resolve(strict=True)
        metadata = _dataset_entry(root, "metadata.json").read_bytes()
        meta = _object(metadata)
        count = meta.get("count")
        if meta.get("schema_version") != 3 or meta.get("format") != "pdf" or type(count) is not int or count < 1:
            raise ValueError("This operation requires the schema-v3 PDF preview")
        manifest = _dataset_entry(root, "reports.jsonl").read_bytes()
        source = {"metadata_sha256": sha256(metadata).hexdigest(), "reports_sha256": sha256(manifest).hexdigest()}
        return cls(root, meta, manifest, source)

    def records(self):
        return map(_object, BytesIO(self.manifest))

    def split_records(self):
        return _split_records(self.root, self.records(), self.meta)

    def verify_native(self):
        report = check_pdf_run(self.root, 0, False, include_receipt=True)
        if report["reports_sha256"] != self.source["reports_sha256"] or report["reports"] != self.meta["count"]:
            raise ValueError("Native v3 validation disagrees with the bound manifest")
        return report

    def verify_snapshot(self):
        _verify_snapshot(self.root, self.manifest, self.source)
        for name in _RESERVED - set(_ARTIFACT_DIRS):
            path = self.root / name
            if path.exists() or path.is_symlink():
                raise ValueError(f"Unexpected schema-v3 PDF artifact: {name}")
