# GNN Explanation AC Audit

## Current TPWRS submission

- **Manuscript** *From GNN Explanations to AC-Screened Topology Interventions: A Protocol-Separated Audit on Cascading-Failure Benchmarks*
- **Target journal** IEEE Transactions on Power Systems
- **Current GitHub release** [v2.0.0](https://github.com/HanHanWorks/gnn-explanation-ac-audit/releases/tag/v2.0.0)
- **Zenodo concept DOI** [10.5281/zenodo.23589173](https://doi.org/10.5281/zenodo.23589173)

The current manuscript source and figures are under `paper/tpwrs/`. The release contains the formal AC-screen records, derived tables, protocol-specific base-pass IDs, validation scripts, and checksums under `r2/`. The Zenodo concept DOI resolves to the latest archived release. GitHub release `v1.0.0` and its Zenodo version remain preserved as the earlier RESS submission snapshot.

The formal AC-screen data were first assembled for the RESS revision and are reused in the current TPWRS study. The numerical source records and their scope are documented in `r2/README.md`.

## Historical RESS review archive

The files directly under `paper/` preserve the earlier RESS manuscript snapshot associated with GitHub release `v1.0.0`. They are retained for provenance. The current submission source is `paper/tpwrs/`.

## Contents

```
data/results_json/        285 result JSON files (137 formal indexed artefacts + 148 pilot/auxiliary and phase-0 checkpoint records)
data/results_revision/    new results generated for this revision
  results_quality/        matched-slice SEP, label-free, random, and shuffled-label controls
  results_pg_quality/     PGExplainer per-seed pooled edge agreement and PFR
  results_matched/        IEEE 39 matched 104-graph SEP runs (seeds 2-6)
  results_conn/           joint-connectivity-preserving control (seed 2)
  results_conn5/          joint-connectivity-preserving control (five seeds, 50 samples/seed)
  results_heldout/        held-out-backbone audit on the exact GIN random-test partition (seed 2); includes all six methods, with GSAT retrained on non-test graphs
  results_wrapper/        wrapper AC-call distributions and threshold checks
  results_op/             identical raw top-k sets under public vs sample-conditioned protocols
  results_statistics/      effect-size and Wilcoxon tables used in Section 3.8
  results_split_indices.json  exact per-seed train/eval indices
data/figure_csv/          CSV files used to draw Figures 2-5
revision_summary.md/json   generated aggregation digest used for the revision
paper/tpwrs/              current IEEE TPWRS manuscript source and figures
figures/Figure1_source.svg  vector source for Figure 1
code/                     analysis, aggregation, figure, and verification scripts
code/build_figure1.sh       regenerates the Figure 1 PDF from the SVG
mapping/                  branch-mapping tables
docs/                     verification log and reproduction notes
manifest.json             the 137 formal artefacts indexed in the initial submission
manifest.csv              tabular index of the same artefacts
cascade_denominators.json population denominators
MANIFEST.sha256           checksums for the legacy archive, citation metadata, and current TPWRS sources
```

Figure 1 is maintained as a vector drawing (`figures/Figure1_source.svg`) and converted with
`code/build_figure1.sh` using `rsvg-convert`. The Python scripts generate Figures 2-5 and the
tables. They read the working tree from the `RESS_ROOT` environment variable (default: the
repository root); set it to a checkout containing `server_data/phase1` and
`LaTeX_Source_Files/figures` before running the aggregation and figure scripts.

## Environment

The reported run used Python 3.11.13, numpy 1.26.4, scipy 1.16.3, pandas 2.3.3,
scikit-learn 1.3.2, pandapower 3.5.4, PyTorch 2.2.2, torch-geometric 2.8.0,
matplotlib 3.11.2, statsmodels 0.15.0, networkx 3.6.1, PyYAML 6.0.1, tensorboard 2.21.0. The pinned environment is in
`requirements.txt` and `environment_powergraph.yml`.

The raw PowerGraph data and the MATPOWER case files are public and are not
redistributed here. Set `ROOT` to a directory containing
`datasets/PowerGraph/data_cascades/{ieee24,ieee39,uk}/raw` and
`datasets/PowerGraph-Node/13_Power_system/{IEEE24,IEEE39,UK}/System.m`.

## TPWRS manuscript sources

The current editable source is in `paper/tpwrs/`. It contains `main.tex`, the bibliography, all manuscript figure PDFs, and the supplementary-results source. The data/code availability statement points to the Zenodo concept DOI and release `v2.0.0`.

## Verification

```bash
python code/verify_archive.py
python3.11 r2/code/verify_public_data.py
```

The script validates every SHA-256 checksum in `MANIFEST.sha256`, compiles all
47 Python files, counts the 137 formal artefacts, checks the 38/46/99 branch
mappings and the five figure-level CSV files, and confirms that the
population-denominator file is present.

## Reproduction

The legacy review archive and the current formal AC-screen package can be checked with the commands above.

The aggregation, table, and figure scripts are under `code/`. `code/run_heldout_extra.py` reruns the GSAT/SubgraphX exact-test-partition audit; `code/make_figures.py` regenerates Figures 2--5. They read the
archive root from the `RESS_ROOT` environment variable and default to the archive
root, so the commands above run from a clean extraction. The mapping from each
manuscript table and figure to its source files, and the commands used in the
revision, are listed in `docs/reproduction_notes.md`.

## Formal versus auxiliary artefacts

The initial submission indexed 137 experiment JSON artefacts. All 137 are present
in `data/results_json/` and listed in `manifest.json`. The directory also contains
148 pilot, smoke-test, phase-0 checkpoint, and unindexed artefacts that were retained for transparency;
they are not used for any formal claim. `verify_archive.py` checks the 137 formal
files separately.

## Legacy operating-point artefacts

`data/results_json/results_*_operating_point_v10_s2_n*.json` are initial-submission artefacts retained to preserve the 137-artefact provenance. They are superseded by the corrected `data/results_revision/results_op/*_op_raw.json` files and must not be used for Table 9, Figure 5, or Section 5.7.


## R2 formal AC-screen results

The tagged data snapshot [`r2-2026-11-19.1`](https://github.com/HanHanWorks/gnn-explanation-ac-audit/tree/r2-2026-11-19.1/r2) contains 15 formal JSONL batches for IEEE 24, IEEE 39, and UK (seeds 2–6), derived summary tables, protocol-specific base-pass sample IDs, aggregation scripts, a validation report, and SHA-256 checksums. The records include 12,600 base-screen and 302,582 intervention evaluations. The current root release `v2.0.0` also contains the TPWRS manuscript source and cites the Zenodo concept DOI above.

Use `r2/README.md` for contents, validation, and summary-regeneration commands. The snapshot supports inspection and regeneration of summary tables from the saved outcomes; it does not support a cold-start solver rerun. Public benchmark inputs, MATPOWER cases, frozen branch rankings, and model checkpoints are not redistributed. The full-rerun requirements and third-party source limitations are documented in the R2 README.
