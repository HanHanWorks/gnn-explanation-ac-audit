# Formal AC-Screen Result Data

**Current associated manuscript:** *From GNN Explanations to AC-Screened Topology Interventions: A Protocol-Separated Audit on Cascading-Failure Benchmarks*, prepared for IEEE Transactions on Power Systems.

This folder contains the formal AC-screen outputs and derived tables under the immutable `r2-2026-11-19.1` data snapshot. The records were first assembled during the earlier RESS revision and are reused in the current TPWRS manuscript. The top-level release `v2.0.0` adds the current manuscript source and cites the Zenodo concept DOI `10.5281/zenodo.23589173`.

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

## Truth-mask completion estimands

`tables/truth_padding.csv` reports three quantities separately: `sample_macro_mean_PFR` (average binary completion outcomes within each evaluation, then average evaluations), `pooled_completion_PFR` (all binary outcomes pooled), and `mean_completion_level_overall_PFR` (the mean of completion-specific overall rates). It also reports numerator/denominator counts and whether the evaluation-by-completion panel is balanced. These estimates are generally distinct. For the IEEE 39 public panel they coincide because each of the same 520 evaluations has all 30 completions: each estimate is 1,788/15,600 = 11.461538%. The 15,600 completion records are repeated outcomes, not independent graph evaluations.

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
