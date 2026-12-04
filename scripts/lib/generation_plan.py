"""R4.2: compose a schema-v2 run once, in report order, into a canonical and verifiable plan.

Composition depends on the whole run (the gap-filling schedule and coverage counters), so a
shard cannot compose its own reports. The plan stores every composed render job exactly, with
the input, source and coverage fingerprints that rendering and merging must reproduce.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import stat
from typing import Iterator

PLAN_SCHEMA_VERSION = 1
MAX_ROWS_PER_REPORT = 25  # ReportComposer step 4b caps each report at 25 tests.
SETTINGS = ("count", "seed", "format", "tiers", "dpi", "name_style", "european", "sft", "dpo", "grpo",
            "coordinates", "simulated_reference_ranges", "include_heuristic_numerics", "min_loinc_coverage")
_HASHED_OUT = ("plan_sha256", "locations")


def canonical_header(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_line(value) -> bytes:
    # Composition order is deterministic and dict order can be semantic for templates, so keep it.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _dataclasses():
    from .report_composer import ReportContent, ReportTest
    from .template_engine import StochasticVariation

    return {cls.__name__: cls for cls in (ReportContent, ReportTest, StochasticVariation)}


def encode(value):
    """Tag tuples and the three whitelisted dataclasses so decoding restores identical objects."""
    if is_dataclass(value) and not isinstance(value, type):
        name = type(value).__name__
        if _dataclasses().get(name) is not type(value):
            raise ValueError(f"Cannot plan dataclass {name}")
        return {"$dataclass": name, "fields": {item.name: encode(getattr(value, item.name)) for item in fields(value)}}
    if isinstance(value, tuple):
        return {"$tuple": [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) and not key.startswith("$") for key in value):
            raise ValueError("Planned objects need string keys that do not start with $")
        return {key: encode(item) for key, item in value.items()}
    if value is None or type(value) in (bool, int, str) or (type(value) is float and isfinite(value)):
        return value
    raise ValueError(f"Cannot plan a value of type {type(value).__name__}")


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        if "$tuple" in value:
            if value.keys() != {"$tuple"} or not isinstance(value["$tuple"], list):
                raise ValueError("Malformed planned tuple")
            return tuple(decode(item) for item in value["$tuple"])
        if "$dataclass" in value:
            cls = _dataclasses().get(value.get("$dataclass"))
            if value.keys() != {"$dataclass", "fields"} or cls is None or not isinstance(value["fields"], dict) \
                    or value["fields"].keys() != {item.name for item in fields(cls)}:
                raise ValueError("Malformed planned dataclass")
            return cls(**{key: decode(item) for key, item in value["fields"].items()})
        return {key: decode(item) for key, item in value.items()}
    return value


def _inputs(args):
    from generate_complete_synthetic import GENERATOR_SOURCES, PACK_GENERATOR_SOURCES
    from .dataset_output import file_sha256
    from .input_pack import resolve_input_pack
    from .report_composer import ReportComposer

    pack = resolve_input_pack(args.terminology_pack) if args.terminology_pack is not None else None
    if pack is not None and args.include_heuristic_numerics and not pack.extended:
        raise ValueError("--include-heuristic-numerics conflicts with the compiled pack policy")
    composer = ReportComposer(str(args.data_dir), include_heuristic_numerics=args.include_heuristic_numerics,
                              name_style=args.name_style, strict_input_ranges=True, input_pack=pack)
    data_hashes = {name: file_sha256(path) for name, path in composer.input_paths.items()}
    if pack is not None:
        data_hashes["terminology_pack_manifest"] = pack.manifest_sha256
    sources = PACK_GENERATOR_SOURCES if pack is not None else GENERATOR_SOURCES
    return composer, pack, data_hashes, {name: file_sha256(path) for name, path in sources.items()}


def _settings(args):
    return {name: getattr(args, name) for name in SETTINGS}


def _plan_digest(header):
    return sha256(canonical_header({key: value for key, value in header.items() if key not in _HASHED_OUT})).hexdigest()


def create_plan(args: argparse.Namespace, output: Path, *, shard_size: int) -> dict:
    """Compose every report of a schema-v2 run once and publish plan.json and plan.jsonl."""
    from generate_complete_synthetic import _work_items
    from .dataset_output import staged_output
    from .input_pack import PACK_SIMULATION_REVISION
    from .report_layout import visible_ground_truth
    from .template_engine import TemplateEngine
    from .value_generator import SIMULATION_REVISION

    if args.schema_version != 2:
        raise ValueError("Generation plans cover the schema-v2 generator; schema-v3 reports compose independently")
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("The shard size must be a positive integer")
    composer, pack, data_hashes, source_hashes = _inputs(args)
    eligible = composer.eligible_loincs
    if not eligible:
        raise ValueError("The input catalog contains no eligible LOINCs")
    minimum = args.min_loinc_coverage
    if minimum > args.count:
        raise ValueError(f"--min-loinc-coverage {minimum} exceeds the report count {args.count}; "
                         "each code appears at most once per report")
    if len(eligible) * minimum > MAX_ROWS_PER_REPORT * args.count:
        raise ValueError(f"{len(eligible)} eligible codes × {minimum} cannot fit in {args.count} reports of at most "
                         f"{MAX_ROWS_PER_REPORT} rows per report")
    template_text_revision = 2 if args.name_style == "routine-es" else 1
    loincs, report_ids = Counter(), set()
    shards, offsets = [], []
    with staged_output(Path(output).absolute()) as stage:
        digest = sha256()
        position = 0
        with (stage / "plan.jsonl").open("xb") as stream:
            jobs = _work_items(args, Path("."), composer, TemplateEngine(), template_text_revision)
            for index, job in enumerate(jobs):
                report_id = job.report.report_id
                if report_id in report_ids:
                    raise ValueError(f"Repeated planned report ID {report_id}")
                report_ids.add(report_id)
                encoded_report, encoded_template = encode(job.report), encode(job.template)
                if (decode(encoded_report), decode(encoded_template)) != (job.report, job.template):
                    raise ValueError(f"{report_id}: composed content does not round-trip exactly")
                for row in visible_ground_truth(job.report, job.template)["results"]:
                    loincs[row["loinc"]] += 1
                line = canonical_line({"index": index, "report_id": report_id, "seed": job.seed, "tier": job.tier,
                                       "report": encoded_report, "template": encoded_template}) + b"\n"
                stream.write(line)
                digest.update(line)
                offsets.append((position, len(line), sha256(line).hexdigest()))
                position += len(line)
        if len(offsets) != args.count:
            raise ValueError("The composer did not yield the requested report count")
        unexpected = sorted(loincs.keys() - eligible)
        if unexpected:
            raise ValueError(f"Planned {len(unexpected)} codes outside the eligible registry: {unexpected[:5]}")
        under = sorted(code for code in eligible if loincs[code] < minimum)
        if under:
            raise ValueError(f"{len(under)} of {len(eligible)} eligible LOINCs appeared fewer than {minimum} times "
                             f"(examples: {', '.join(under[:5])}); no media was rendered. "
                             "Increase --count or lower --min-loinc-coverage.")
        for shard_id, start in enumerate(range(0, args.count, shard_size)):
            stop = min(start + shard_size, args.count)
            lines = sha256()
            for _, _, line_digest in offsets[start:stop]:
                lines.update(bytes.fromhex(line_digest))
            shards.append({"shard_id": shard_id, "start": start, "stop": stop, "offset": offsets[start][0],
                           "length": sum(length for _, length, _ in offsets[start:stop]),
                           "line_digests_sha256": lines.hexdigest()})
        header = {
            "plan_schema_version": PLAN_SCHEMA_VERSION, "generator_schema_version": 2, "settings": _settings(args),
            "simulation_revision": PACK_SIMULATION_REVISION if pack is not None else SIMULATION_REVISION,
            "template_text_revision": template_text_revision, "count": args.count, "shard_size": shard_size,
            "input_sha256": data_hashes, "source_sha256": source_hashes,
            "eligible_loincs_sha256": sha256("\n".join(sorted(eligible)).encode("utf-8")).hexdigest(),
            "coverage": {"loinc_counts": {code: loincs[code] for code in sorted(eligible)},
                         "unique_loincs_covered": len(loincs), "min_loinc_count": min(loincs[c] for c in eligible)},
            "lines_sha256": digest.hexdigest(), "shards": shards,
            "locations": {"data_dir": str(Path(args.data_dir).resolve()) if args.terminology_pack is None else None,
                          "terminology_pack": None if args.terminology_pack is None
                          else str(Path(args.terminology_pack).resolve())},
        }
        header["plan_sha256"] = _plan_digest(header)
        (stage / "plan.json").write_bytes(canonical_header(header) + b"\n")
    return header


@dataclass(frozen=True)
class Plan:
    root: Path
    header: dict
    lines: bytes

    @property
    def plan_sha256(self) -> str:
        return self.header["plan_sha256"]

    def shard(self, shard_id: int) -> dict:
        shards = self.header["shards"]
        if type(shard_id) is not int or not 0 <= shard_id < len(shards):
            raise ValueError(f"Shard {shard_id!r} is not in this plan")
        return shards[shard_id]

    def jobs(self, start: int, stop: int, output: Path) -> Iterator[tuple[int, str, object]]:
        """Yield (index, line SHA-256, RenderJob) for the half-open range, writing into ``output``."""
        from generate_complete_synthetic import RenderJob

        settings = self.header["settings"]
        if not 0 <= start <= stop <= self.header["count"]:
            raise ValueError("Requested plan range lies outside the plan")
        lines = self.lines.splitlines(keepends=True)
        for index in range(start, stop):
            line = lines[index]
            record = json.loads(line)
            if (canonical_line(record) + b"\n" != line or record.get("index") != index
                    or record.keys() != {"index", "report_id", "seed", "tier", "report", "template"}):
                raise ValueError(f"Plan line {index} is not canonical or is out of order")
            report = decode(record["report"])
            if report.report_id != record["report_id"]:
                raise ValueError(f"Plan line {index} names another report")
            yield index, sha256(line).hexdigest(), RenderJob(
                report, decode(record["template"]), record["seed"], record["tier"], Path(output), settings["format"],
                settings["dpi"], settings["coordinates"])

    def generator_args(self, output: Path, workers: int) -> argparse.Namespace:
        """Rebuild the generator's validated settings for the publishing path."""
        from generate_complete_synthetic import parse_args

        settings = self.header["settings"]
        argv = ["--output", str(output), "--workers", str(workers), "--count", str(settings["count"]),
                "--seed", str(settings["seed"]), "--format", settings["format"],
                "--tiers", ",".join(repr(value) for value in settings["tiers"]), "--dpi", str(settings["dpi"]),
                "--name-style", settings["name_style"], "--min-loinc-coverage", str(settings["min_loinc_coverage"]),
                "--european" if settings["european"] else "--no-european"]
        if settings["format"] != "pdf":
            argv += [f"--{'' if settings[mode] else 'no-'}{mode}" for mode in ("sft", "dpo", "grpo")]
        argv += [flag for flag, enabled in (("--coordinates", settings["coordinates"]),
                                             ("--simulated-reference-ranges", settings["simulated_reference_ranges"]),
                                             ("--include-heuristic-numerics", settings["include_heuristic_numerics"]))
                 if enabled]
        locations = self.header["locations"]
        argv += (["--terminology-pack", locations["terminology_pack"]] if locations["terminology_pack"]
                 else ["--data-dir", locations["data_dir"]])
        args = parse_args(argv)
        if canonical_header(_settings(args)) != canonical_header(settings):
            raise ValueError("Plan settings do not survive the generator's argument validation")
        return args

    def verify_environment(self) -> None:
        """Require the current inputs and generator sources to match the plan's fingerprints."""
        _, _, data_hashes, source_hashes = _inputs(self.generator_args(Path("unused"), 1))
        for label, current, recorded in (("input", data_hashes, self.header["input_sha256"]),
                                         ("generator source", source_hashes, self.header["source_sha256"])):
            changed = sorted(name for name in current.keys() | recorded.keys() if current.get(name) != recorded.get(name))
            if changed:
                raise ValueError(f"Plan {label} fingerprint differs: {', '.join(changed)}")


def load_plan(path: Path) -> Plan:
    root = Path(path).resolve(strict=True)
    if {entry.name for entry in root.iterdir()} != {"plan.json", "plan.jsonl"}:
        raise ValueError("A plan directory holds exactly plan.json and plan.jsonl")
    for name in ("plan.json", "plan.jsonl"):
        if not stat.S_ISREG((root / name).lstat().st_mode):
            raise ValueError(f"Plan file must be a regular file: {name}")
    raw = (root / "plan.json").read_bytes()
    header = json.loads(raw)
    if canonical_header(header) + b"\n" != raw or header.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError("plan.json is not a canonical plan-v1 header")
    if header.get("plan_sha256") != _plan_digest(header):
        raise ValueError("plan.json differs from its plan_sha256")
    lines = (root / "plan.jsonl").read_bytes()
    if sha256(lines).hexdigest() != header["lines_sha256"]:
        raise ValueError("plan.jsonl differs from its recorded SHA-256")
    split = lines.splitlines(keepends=True)
    if len(split) != header["count"]:
        raise ValueError("plan.jsonl line count differs from the plan")
    expected_start = 0
    for shard_id, shard in enumerate(header["shards"]):
        start, stop = shard["start"], shard["stop"]
        if shard["shard_id"] != shard_id or start != expected_start or not start < stop:
            raise ValueError("Plan shards must be contiguous, ordered and nonempty")
        digest = sha256()
        for line in split[start:stop]:
            digest.update(sha256(line).digest())
        if digest.hexdigest() != shard["line_digests_sha256"] or \
                lines[shard["offset"]:shard["offset"] + shard["length"]] != b"".join(split[start:stop]):
            raise ValueError(f"Plan shard {shard_id} differs from its recorded lines")
        expected_start = stop
    if expected_start != header["count"]:
        raise ValueError("Plan shards do not cover every report exactly once")
    return Plan(root, header, lines)
