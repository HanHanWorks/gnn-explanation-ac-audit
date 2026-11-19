#!/usr/bin/env python3
"""Verify the path-scrubbed R2 formal-result candidate package."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ARCHIVE = {
    f"results/{system}_s{seed}.jsonl"
    for system in ("ieee24", "ieee39", "uk") for seed in range(2, 7)
}
EXPECTED_FILES = {
    "README.md", "release_gate.json", "inputs/design.json",
    "results/r2_formal_jsonl.tar.gz", "code/r2_summarize.py",
    "code/r2_write_tables.py", "code/verify_public_data.py",
    "tables/base_pass_sample_ids.csv", "tables/base_states.csv",
    "tables/budget_contrasts.csv", "tables/budget_outcomes.csv",
    "tables/coverage.csv", "tables/fixed5_outcomes.csv",
    "tables/legacy_random_public_ieee39.csv", "tables/nc_transitions.csv",
    "tables/query_diagnostics.csv", "tables/r2_summary.md",
    "tables/solver_sensitivity.csv", "tables/truth_padding.csv",
    "tables/truth_size_distribution.csv",
}
PATH_MARKERS = (b"/" + b"Users/", b"/" + b"Volumes/", b"/" + b"home/")
EXPECTED_TOTALS = {"meta": 15, "base": 12600, "intervention": 302582}
ALLOWED_STATUSES = {"feasible", "island", "non_converged", "voltage"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sums_text(paths: list[Path]) -> str:
    return "".join(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in sorted(paths))


def fail(message: str) -> None:
    raise ValueError(message)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-sums", action="store_true", help="Regenerate SHA256SUMS for this exact candidate file set")
    args = ap.parse_args()
    sums = ROOT / "SHA256SUMS"
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and p != sums}
    if actual != EXPECTED_FILES:
        fail(f"file-set mismatch: extra={sorted(actual-EXPECTED_FILES)}, missing={sorted(EXPECTED_FILES-actual)}")
    if args.write_sums:
        sums.write_text(sums_text([ROOT / rel for rel in sorted(EXPECTED_FILES)]))
    if not sums.exists():
        fail("missing SHA256SUMS")
    listed = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        if rel in listed:
            fail(f"duplicate checksum entry: {rel}")
        listed[rel] = digest
    if set(listed) != EXPECTED_FILES:
        fail(f"manifest mismatch: extra={sorted(set(listed)-EXPECTED_FILES)}, missing={sorted(EXPECTED_FILES-set(listed))}")
    for rel, digest in listed.items():
        if sha256(ROOT / rel) != digest:
            fail(f"checksum mismatch: {rel}")
    for rel in sorted(EXPECTED_FILES):
        if rel.endswith(".gz"):
            continue
        if any(marker in (ROOT / rel).read_bytes() for marker in PATH_MARKERS):
            fail(f"absolute machine path found in {rel}")
    archive = ROOT / "results/r2_formal_jsonl.tar.gz"
    totals = Counter()
    statuses = Counter()
    exception_types = Counter()
    screen_warning_events = 0
    pass_mismatches = 0
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if len(names) != 15 or set(names) != EXPECTED_ARCHIVE or len(set(names)) != len(names):
            fail("formal archive members differ from the 15 expected result files")
        for m in members:
            if not m.isfile() or Path(m.name).name.startswith("._"):
                fail(f"non-regular or AppleDouble archive member: {m.name}")
            content = tf.extractfile(m).read()
            if any(marker in content for marker in PATH_MARKERS):
                fail(f"absolute machine path found in archive member {m.name}")
            filename = Path(m.name).name
            stem, seed_text = Path(filename).stem.rsplit("_s", 1)
            seed = int(seed_text)
            with tf.extractfile(m) as stream:
                first = True
                for line_no, line in enumerate(stream, 1):
                    row = json.loads(line)
                    kind = row.get("record_type")
                    if kind not in {"meta", "base", "intervention"}:
                        fail(f"unexpected record type in {filename}:{line_no}")
                    totals[kind] += 1
                    if first:
                        first = False
                        if kind != "meta" or row.get("system") != stem or int(row.get("seed")) != seed:
                            fail(f"batch metadata mismatch in {filename}")
                    elif kind == "meta":
                        fail(f"duplicate meta record in {filename}")
                    if kind in {"base", "intervention"}:
                        if row.get("system") != stem or int(row.get("seed")) != seed:
                            fail(f"record identity mismatch in {filename}:{line_no}")
                        screen = row.get("screen") or {}
                        status = screen.get("status")
                        if status not in ALLOWED_STATUSES:
                            fail(f"unexpected screen status in {filename}:{line_no}: {status}")
                        statuses[status] += 1
                        exception = screen.get("exception_type")
                        if exception:
                            exception_types[exception] += 1
                            if exception != "LoadflowNotConverged":
                                fail(f"unexpected solver exception in {filename}:{line_no}: {exception}")
                        screen_warning_events += len(screen.get("warnings") or [])
                        if bool(screen.get("pass")) != (status == "feasible"):
                            pass_mismatches += 1
            if first:
                fail(f"empty archive member: {filename}")
    if dict(totals) != EXPECTED_TOTALS:
        fail(f"record totals mismatch: {dict(totals)}")
    if statuses.get("error", 0) or pass_mismatches:
        fail(f"screen status error or pass/status mismatch: errors={statuses.get('error', 0)}, mismatches={pass_mismatches}")
    gate = json.loads((ROOT / "release_gate.json").read_text())
    if gate["source_summary_release_gate"].get("status") != "PASS":
        fail("source result summary gate is not PASS")
    if gate["source_summary_release_gate"].get("errors") != {} or gate["source_summary_release_gate"].get("warnings") != {}:
        fail("source summary gate has errors or warnings")
    validation = gate["source_independent_validation"]
    expected_validation = {"release_pass": True, "n_result_files": 15, "n_evaluation_rows": 315182,
                           "n_base_records": 12600, "n_frozen_rankings": 21626,
                           "n_required_groups": 1885, "errors": {}, "warnings": {}}
    if validation != expected_validation:
        fail(f"source independent validation metadata mismatch: {validation}")
    print("PASS: 20 files match SHA256SUMS; 15 JSONL batches; 12,600 base + 302,582 interventions; clean source release gates")
    print("Observed screen outcomes:", json.dumps(dict(sorted(statuses.items())), sort_keys=True))
    print("Recorded LoadflowNotConverged exceptions:", exception_types.get("LoadflowNotConverged", 0))
    print("Solver warning events retained:", screen_warning_events)
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
