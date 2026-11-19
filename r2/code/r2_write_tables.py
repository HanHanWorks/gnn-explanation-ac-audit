#!/usr/bin/env python3
"""Write revision tables directly from validated result summaries."""
import argparse
import hashlib
import json
from pathlib import Path

SYSTEMS = ['ieee24', 'ieee39', 'uk']
NAMES = {'ieee24': 'IEEE 24', 'ieee39': 'IEEE 39', 'uk': 'UK'}
METHODS = ['SEP', 'random', 'absQ', 'absPQ', 'pgexplainer', 'gnnexplainer', 'gradcam', 'gsat', 'subgraphx']
LABELS = {'SEP': 'SEP', 'random': 'Random', 'absQ': '$|Q|$', 'absPQ': '$|P|+|Q|$',
          'pgexplainer': 'PGExplainer', 'gnnexplainer': 'GNNExplainer', 'gradcam': 'Grad-CAM',
          'gsat': 'GSAT', 'subgraphx': 'SubgraphX'}
PROTOCOLS = ['public', 'outage_public', 'reconstructed']
PNAMES = {'public': 'Public', 'outage_public': 'Outage retained', 'reconstructed': 'Reconstructed'}


def one(rows, **values):
    matches = [r for r in rows if all(r.get(k) == v for k, v in values.items())]
    if len(matches) != 1:
        raise ValueError('Expected one result for %s, found %s' % (values, len(matches)))
    return matches[0]


def count(row):
    return '%d/%d' % (row['pass_n'], row['n']) if row['n'] else r'\textemdash'


def pct(value):
    return ('%.1f' % (100 * value)) if value is not None else r'\textemdash'


def table(caption, label, spec, headings, rows, note=''):
    text = [r'\begin{table}[!htbp]', r'\centering', r'\caption{%s}' % caption,
            r'\label{%s}' % label, r'\small', r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{%s}' % spec, r'\toprule', ' & '.join(headings) + r' \\', r'\midrule']
    for row in rows:
        text.append(r'\midrule' if row is None else ' & '.join(map(str, row)) + r' \\')
    text += [r'\bottomrule', r'\end{tabular}']
    if note:
        text += [r'\begin{flushleft}\footnotesize ' + note + r'\end{flushleft}']
    return '\n'.join(text + [r'\end{table}', ''])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    source = args.root / 'results/r2_summary.json'
    data = json.loads(source.read_text())
    if data['release_gate']['status'] != 'PASS' or data['metadata']['allow_partial']:
        raise ValueError('Only complete, passed summary may enter the manuscript')
    output = args.root / 'manuscript/tables'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for p in PROTOCOLS:
        for s in SYSTEMS:
            r = one(data['base_states'], system=s, protocol=p, seed='pooled')
            records.append([PNAMES[p], NAMES[s], count(r), str(r['unique_graph_n']),
                            str(r['island_n']), str(r['non_converged_n']), str(r['voltage_n'])])
    (output / 'r2_base.tex').write_text(table(
        'Pre-deletion screen at 100 iterations. Counts retain graph--seed evaluations; repeated graphs are not independent observations.',
        'tab:r2_base', 'llrrrrr', ['State', 'System', 'Pass/all', 'Graphs', 'Island', 'NC', 'Voltage'], records,
        'Public restores the full topology; outage retained keeps the public dispatch and removes the sample outage; reconstructed also replaces injections. Each passing base defines one method-independent subset.'))
    records = []
    for p in PROTOCOLS:
        if records:
            records.append(None)
        for i, m in enumerate(METHODS):
            cells = []
            for s in SYSTEMS:
                r = one(data['fixed5_outcomes'], system=s, protocol=p, seed='pooled', method=m,
                        subset='base_pass', budget='fixed5')
                cells.append(count(r))
            records.append([PNAMES[p] if i == 0 else '', LABELS[m]] + cells)
    (output / 'r2_methods.tex').write_text(table(
        'Post-deletion passes on the shared pre-deletion-passing subset for each state, with exactly five available branches deleted. All screens use 100 iterations.',
        'tab:r2_methods', 'llrrr', ['State', 'Ranking', 'IEEE 24', 'IEEE 39', 'UK'], records,
        'Entries are passes/evaluations. Core rankings use seeds 2--6. GSAT uses available extractors (seeds 2--4 on IEEE 24/39, seed 2 on UK); SubgraphX uses seed 2 (200/104/50 graphs). Within every available seed, all methods use the same independently defined base-passing sample IDs. Reduced-method rows therefore have smaller denominators. Full all-sample rates and per-seed paired contrasts are released separately.'))
    records = []
    for s in SYSTEMS:
        t = one(data['truth_size_distribution'], system=s)
        row = [NAMES[s], '%.3f' % t['truth_size_mean']]
        for m, b in [('truth', 'truth_size'), ('SEP', 'truth_size'), ('random', 'truth_size'), ('SEP', 'fixed5'), ('random', 'fixed5')]:
            r = one(data['budget_outcomes'], system=s, protocol='public', seed='pooled', method=m, budget=b, subset='base_pass')
            row.append(pct(r['PFR']))
        padded = one(data['truth_padding'], system=s, protocol='public', seed='pooled', subset='base_pass')
        row.append('%.2f' % (100 * padded['sample_macro_mean_PFR']))
        records.append(row)
    (output / 'r2_budget.tex').write_text(table(
        'Budget-controlled public-case screening rates (percent, 100 iterations; shared base-passing samples). The truth mask contains $q_i=|T_i|$ available edges, rather than five edges for every graph.',
        'tab:r2_budget', 'lrrrrrrr', ['System', r'Mean $q_i$', r'Truth $q_i$', r'SEP $q_i$', r'Random $q_i$', 'SEP 5', 'Random 5', 'Truth+ 5'], records,
        'Truth+ retains the truth edges and adds available branches uniformly at random to reach five. The CSV reports the sample-macro mean (average completions within each evaluation, then evaluations), the pooled completion rate (all binary outcomes pooled), and the mean completion-level overall rate separately. They coincide here because each evaluation has 30 completions and every completion covers the same evaluations. Each equals 1,788/15,600 = 11.461538\% for IEEE 39/public; the 30 repeats do not increase the evaluation denominator.'))
    records = []
    for m in ['pgexplainer', 'absQ', 'absPQ']:
        cells = []
        for limit in [10, 50, 100]:
            r = one(data['solver_sensitivity'], system='ieee39', method=m, seed='pooled', max_iteration=limit, budget='fixed5')
            cells += [str(r['converged_n']), str(r['pass_n'])]
        records.append([LABELS[m]] + cells)
    (output / 'r2_solver.tex').write_text(table(
        'IEEE 39 solver sensitivity on exactly the same frozen top-five sets (520 graph--seed evaluations per ranking at every limit). C is solver convergence; P is the full restricted-screen pass count.',
        'tab:r2_solver', 'lrrrrrr', ['Ranking', 'C10', 'P10', 'C50', 'P50', 'C100', 'P100'], records,
        'Convergence alone can occur on a disconnected supplied component and is insufficient to pass. Topology-first outcomes are reported separately from the legacy solver-first taxonomy. Per-instance iteration counts and transitions from the original numerical non-convergence group are supplied in the archive.'))
    records = []
    for m in ['pgexplainer', 'absQ', 'absPQ']:
        initial = one(data['solver_sensitivity'], system='ieee39', method=m, seed='pooled', max_iteration=10, budget='fixed5')
        trans = [r for r in data['nc_transitions'] if r['system'] == 'ieee39' and r['method'] == m and r['seed'] == 'pooled' and r['to_iteration'] == 100]
        records.append([LABELS[m], str(initial['legacy_non_converged_n']),
                        str(sum(r['n'] for r in trans if r['to_converged'])),
                        str(sum(r['n'] for r in trans if r['to_strict_status'] == 'feasible')),
                        str(sum(r['n'] for r in trans if not r['to_converged'])),
                        str(sum(r['n'] for r in trans if r['to_strict_status'] == 'island'))])
    (output / 'r2_transitions.tex').write_text(table(
        'Outcomes at 100 iterations within each original IEEE 39 legacy numerical non-convergence group. The frozen deletion set is unchanged.',
        'tab:r2_transitions', 'lrrrrr', ['Ranking', 'NC10', 'Converged100', 'Pass100', 'Still NC100', 'Island100'], records,
        'Island100 is determined independently of the Newton--Raphson result and can overlap either convergence column. A numerical failure is not interpreted as proof of physical infeasibility.'))
    manifest = {'summary_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'tables': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('r2_*.tex')}}
    (output / 'r2_tables_provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
