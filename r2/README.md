# R2 Formal AC-Screen Results (tagged public snapshot)

**Manuscript:** JRESS-D-26-06831R1, *From Explanation Agreement to Operability: A Restricted AC Screening Audit of GNN Explanations for Cascading-Failure Risk Assessment*.

This folder contains the formal R2 AC-screen outputs and final derived tables, published as the `r2-2026-11-19` GitHub snapshot. No license file is supplied, and this package does not grant rights to third-party material.

## Contents

- `results/r2_formal_jsonl.tar.gz`: the 15 formal JSONL batches (IEEE 24, IEEE 39, UK; seeds 2–6). The JSONL records contain 12,600 base-screen records and 302,582 intervention records, plus 15 batch metadata records.
- `tables/`: final CSV and Markdown tables derived from the formal results, plus the compact historical-random diagnostic CSV. `base_pass_sample_ids.csv` lists the protocol-specific sample IDs used for common-base conditioning.
- `inputs/design.json`: frozen design counts, protocols, solver limits, and budgets; it contains no machine-specific paths.
- `code/r2_summarize.py` and `code/r2_write_tables.py`: Python standard-library scripts for recomputing the summary and for generating manuscript TeX tables from that summary.
- `code/verify_public_data.py`, `release_gate.json`, and `SHA256SUMS`: package integrity and record-level validation.

## Recompute the summary

Run these commands from this folder in a disposable copy, because extraction and aggregation write generated files:

```sh
cp -R . /tmp/r2-public-rebuild
cd /tmp/r2-public-rebuild
tar -xzf results/r2_formal_jsonl.tar.gz -C .
python3.11 code/r2_summarize.py --root .
python3.11 code/r2_write_tables.py --root .
```

The formal results and ranking-hash metadata allow the reported summary to be recomputed. The frozen ranking files themselves are not part of this snapshot. The generated aggregation therefore does not independently replay or validate the ranking-generation stage.

## Scope and limitations

This package contains saved formal screen outputs and derived tables. It does not contain the public PowerGraph raw inputs, MATPOWER cases, model checkpoints, ranking-generation source dependencies, or archived R1 material. Those inputs and software are not redistributed here. A fresh ranking generation or cold-start AC-solver rerun is not supported by this package alone; the original public inputs and appropriate software/checkpoints must be obtained and licensed separately.

The archived JSONL records retain solver non-convergence events and solver warnings as experimental outcomes. Those are distinct from the clean package-validation gate recorded in `release_gate.json`.

## Provenance and licensing

The results concern the public PowerGraph cascading-failure benchmark and MATPOWER network cases, which are not included. Users should obtain those sources from their authoritative repositories, cite them, and follow their terms. The upstream PowerGraph-XAI attribution notice in the full internal review package applies only to the identified upstream source subset; that code and all checkpoints are omitted here.

No root repository license or DOI is created by this candidate package. The repository owner should select an appropriate license after confirming rights for the original result files and any third-party-derived material. This snapshot has no DOI and should not be described as a DOI-backed archival deposit.

## Verify

```sh
python3.11 code/verify_public_data.py
```

The verifier checks the exact file set and SHA-256 manifest, rejects machine-specific absolute paths, confirms the 15 expected archive members and their JSONL schemas, verifies record totals/status consistency, and checks the summarized release-gate metadata. Recompute `SHA256SUMS` with `python3.11 code/verify_public_data.py --write-sums` after any authorized package edit, then run the verifier again.
