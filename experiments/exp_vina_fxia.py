import argparse
import csv
import json
import math
import os
import re
import resource
import socket
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, process_time

import meeko
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_CSV = REPO_ROOT / 'data/fxia_2025/fxia_labels.csv'
RECEPTOR_PDB = REPO_ROOT / 'data/fxia_2025/6TS6.pdb'
STRUCTURE_URL = 'https://files.rcsb.org/download/6TS6.pdb'
BOX_SIZE = (20.0, 20.0, 20.0)
EXHAUSTIVENESS = 8
SEED = 0
SINGLE_CORE_SAMPLE = 12


def prepare_receptor(source, out_dir):
    from openmm import Platform
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    coords, protein = [], []
    for line in source.read_text().splitlines():
        if line[21:22] != 'A' or line[16] not in (' ', 'A') or line[76:78].strip() in ('H', 'D'):
            continue
        if line.startswith('ATOM  '):
            protein.append(line[:16] + ' ' + line[17:])
        elif line.startswith('HETATM') and line[17:27] == 'NW5 A 307 ':
            coords.append([float(line[i:i + 8]) for i in (30, 38, 46)])
    assert len(coords) == 33 and protein, 'Expected the 33 heavy atoms of 6TS6 chain A NW5:307 and chain A protein'
    center = np.mean(coords, axis=0).tolist()
    chain = out_dir / '6TS6_chain_A.pdb'
    chain.write_text('\n'.join(protein) + '\nTER\nEND\n')

    # Repair unresolved side-chain heavy atoms and OXT without building missing residues.
    fixer = PDBFixer(filename=str(chain), platform=Platform.getPlatformByName('Reference'))
    fixer.findMissingResidues()
    fixer.missingResidues.clear()
    fixer.findMissingAtoms()
    repaired = {}
    for residue, atoms in [*fixer.missingAtoms.items(), *fixer.missingTerminals.items()]:
        key = f'{residue.chain.id}:{residue.id}:{residue.name}'
        repaired.setdefault(key, []).extend(a if isinstance(a, str) else a.name for a in atoms)
    fixer.addMissingAtoms(seed=1)  # OpenMM uses zero to request an automatic seed.
    fixed = out_dir / '6TS6_chain_A_fixed.pdb'
    with fixed.open('w') as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
    receptor = out_dir / '6TS6_chain_A.pdbqt'
    subprocess.run(['mk_prepare_receptor.py', '--read_pdb', str(fixed), '-p', str(receptor)], check=True)
    assert receptor.stat().st_size > 0
    return receptor, center, repaired


def dock_one(ligand_id, smiles, vina_args):
    t0, cpu0 = perf_counter(), process_time()
    children0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    stage = 'smiles'
    record = {'ligand_id': ligand_id, 'vina_score': None, 'vina_effective_seed': None}
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f'RDKit could not parse SMILES: {smiles}')
        mol = Chem.AddHs(mol)
        stage = 'etkdg'
        params = AllChem.ETKDGv3()
        params.randomSeed = SEED
        params.numThreads = 1
        if AllChem.EmbedMolecule(mol, params) < 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) < 0:
                raise ValueError('ETKDGv3 failed with both distance geometry and random coordinates')
        record['etkdg_random_coords'] = params.useRandomCoords
        stage = 'force_field'
        if AllChem.MMFFHasAllMoleculeParams(mol):
            record['force_field'] = 'MMFF94'
            opt = AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        else:
            record['force_field'] = 'UFF'
            opt = AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        if opt != 0:
            raise ValueError(f'{record["force_field"]} did not converge: {opt}')
        stage = 'ligand_pdbqt'
        setup, = meeko.MoleculePreparation().prepare(mol)
        pdbqt, ok, error = meeko.PDBQTWriterLegacy.write_string(setup)
        if not ok:
            raise ValueError(error)

        with tempfile.TemporaryDirectory(prefix='fxia-vina-') as tmp:
            ligand = Path(tmp) / 'ligand.pdbqt'
            poses = Path(tmp) / 'poses.pdbqt'
            ligand.write_text(pdbqt)
            stage = 'vina'
            proc = subprocess.run([*vina_args, '--ligand', str(ligand), '--out', str(poses)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f'Vina exit {proc.returncode}:\n{proc.stdout}')
            seed = re.search(r'random seed:\s*(-?\d+)', proc.stdout, re.IGNORECASE)
            if seed is None:
                raise RuntimeError(f'Vina did not report its effective seed:\n{proc.stdout}')
            record['vina_effective_seed'] = int(seed[1])
            stage = 'vina_score'
            scores = [float(line.split()[3]) for line in poses.read_text().splitlines()
                      if line.startswith('REMARK VINA RESULT:')]
            if not scores or not all(map(math.isfinite, scores)):
                raise ValueError(f'Missing or non-finite Vina scores: {scores}\n{proc.stdout}')
            record.update(status='ok', vina_score=min(scores))
    except Exception:
        record.update(status='failed', error_stage=stage, error=traceback.format_exc())
    children1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = process_time() - cpu0 + children1.ru_utime - children0.ru_utime + children1.ru_stime - children0.ru_stime
    return record | {'wall_seconds': perf_counter() - t0, 'cpu_core_seconds': cpu}


def rate(seconds, n):
    return {'seconds_per_mol': seconds / n if n else None, 'mol_per_second': n / seconds}


def compute_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_ap(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-y_score, kind='mergesort')
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / n_pos)


def compute_ef(y_true, y_score, frac=0.10):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    n_pos = int(y_true.sum())
    k = max(1, int(round(n * frac)))
    if n_pos == 0:
        return None
    order = np.argsort(-y_score, kind='mergesort')
    hits = int(y_true[order[:k]].sum())
    return float((hits / k) / (n_pos / n))


def _rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=float)
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x, y):
    return _pearson(_rankdata(x), _rankdata(y))


def _kendall(x, y):
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    return float((c - d) / denom) if denom > 0 else None


def evaluate_predictions(label_rows, records):
    score_map = {r['ligand_id']: r['vina_score'] for r in records if r['status'] == 'ok'}
    # Higher -vina_score means stronger binding (more negative kcal/mol -> higher pIC50).
    quant_y, quant_s = [], []
    all_rows = []
    for row in label_rows:
        lid = row['ligand_id']
        if lid not in score_map:
            continue
        score = -float(score_map[lid])
        ic50_uM = float(row['ic50_uM'])
        pic50 = float(row['pIC50_M'])
        is_quant = row.get('label_group', 'quantitative') == 'quantitative' and row.get('relation', '=') == '='
        all_rows.append((lid, score, ic50_uM, pic50, is_quant))
        if is_quant:
            quant_y.append(pic50)
            quant_s.append(score)

    quant_y = np.asarray(quant_y, dtype=float)
    quant_s = np.asarray(quant_s, dtype=float)
    # Centered RMSE after converting Vina kcal/mol to pKd units (/1.364) and centering both
    pred_pkd = quant_s / 1.364
    crmse = float(np.sqrt(np.mean(((pred_pkd - pred_pkd.mean()) - (quant_y - quant_y.mean())) ** 2)))
    out = {
        'n_total_scored': len(all_rows),
        'n_quantitative': int(len(quant_y)),
        'pearson_r': _pearson(quant_s, quant_y) if len(quant_y) >= 2 else None,
        'spearman_rho': _spearman(quant_s, quant_y) if len(quant_y) >= 2 else None,
        'kendall_tau': _kendall(quant_s, quant_y) if len(quant_y) >= 2 else None,
        'crmse_pkd_equiv': crmse,
        'enrichment': {},
    }
    all_scores = np.asarray([r[1] for r in all_rows], dtype=float)
    for name, thresh_uM in (('le_1nM', 0.001), ('le_10nM', 0.01), ('le_100nM', 0.1), ('le_1uM', 1.0)):
        y_bin = np.asarray([1 if (r[4] and r[2] <= thresh_uM) else 0 for r in all_rows], dtype=int)
        out['enrichment'][name] = {
            'n_actives': int(y_bin.sum()),
            'n_total': int(len(y_bin)),
            'auroc': compute_auroc(y_bin, all_scores),
            'ap': compute_ap(y_bin, all_scores),
            'ef10': compute_ef(y_bin, all_scores, 0.10),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels-csv', type=Path, default=LABELS_CSV)
    parser.add_argument('--dir', type=Path, default=REPO_ROOT / 'results/fxia2025_vina')
    parser.add_argument('--receptor-source', type=Path, default=RECEPTOR_PDB)
    parser.add_argument('--receptor-pdbqt', type=Path, default=None)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--no-serial-sample', action='store_true')
    args = parser.parse_args()
    job_id = int(os.environ['SLURM_JOB_ID'])
    cores = int(os.environ['SLURM_CPUS_PER_TASK'])
    node = socket.gethostname()
    assert not node.startswith('login'), f'Docking requires a Slurm compute node: {node}'
    with args.labels_csv.open(newline='') as f:
        label_rows = list(csv.DictReader(f))
    all_rows = [(r['ligand_id'], r['smiles']) for r in label_rows]
    assert len(all_rows) == len({k for k, _ in all_rows}) == 105, f'Expected 105 unique FXIa ligands, got {len(all_rows)}'
    rows = [r for idx, r in enumerate(all_rows) if idx % args.num_shards == args.shard_index]

    out_dir = args.dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source = args.receptor_source.resolve()
    assert source.exists(), f'Missing local receptor PDB: {source}'
    vina_version = subprocess.check_output(['vina', '--version'], text=True).strip()
    print(f'JOB_ID={job_id} NODE={node} CORES={cores} SHARD={args.shard_index}/{args.num_shards} N={len(rows)} {vina_version}', flush=True)
    t0 = perf_counter()
    if args.receptor_pdbqt and args.receptor_pdbqt.exists():
        receptor = args.receptor_pdbqt.resolve()
        coords = []
        for line in source.read_text().splitlines():
            if line[21:22] == 'A' and line[16] in (' ', 'A') and line[76:78].strip() not in ('H', 'D') and line.startswith('HETATM') and line[17:27] == 'NW5 A 307 ':
                coords.append([float(line[i:i + 8]) for i in (30, 38, 46)])
        center = np.mean(coords, axis=0).tolist()
        repaired = {'reused_pdbqt': str(receptor)}
    else:
        receptor, center, repaired = prepare_receptor(source, out_dir)
    receptor_wall = perf_counter() - t0
    print(f'6TS6 chain A, NW5:307 heavy-atom center={center}, box={BOX_SIZE}; repaired={repaired}', flush=True)
    vina_args = ['vina', '--receptor', str(receptor), '--cpu', '1', '--exhaustiveness', str(EXHAUSTIVENESS), '--seed', str(SEED)]
    for name, values in (('center', center), ('size', BOX_SIZE)):
        for axis, value in zip('xyz', values):
            vina_args.extend([f'--{name}_{axis}', str(value)])

    scores_file = out_dir / (f'scores_shard_{args.shard_index}.jsonl' if args.num_shards > 1 else 'scores.jsonl')
    records = []
    steady_start = perf_counter()
    with scores_file.open('w', buffering=1) as stream, ProcessPoolExecutor(max_workers=cores) as pool:
        jobs = [pool.submit(dock_one, k, smiles, vina_args) for k, smiles in rows]
        for done, future in enumerate(as_completed(jobs), 1):
            record = future.result()
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            if record['status'] != 'ok':
                print(f"FAILED {record['ligand_id']} ({record['error_stage']}): {record['error']}", file=sys.stderr, flush=True)
            if done % 5 == 0 or done == len(rows):
                print(f'shard {args.shard_index}: {done}/{len(rows)} finished in {perf_counter() - steady_start:.1f}s', flush=True)
    steady_wall = perf_counter() - steady_start
    wall = perf_counter() - t0

    if args.num_shards > 1 or args.no_serial_sample:
        print(f'Shard {args.shard_index}/{args.num_shards} done: {sum(r["status"]=="ok" for r in records)}/{len(rows)} in {steady_wall:.1f}s', flush=True)
        return

    print(f'Running {SINGLE_CORE_SAMPLE} extra ligands serially for single-core throughput', flush=True)
    sample_t0 = perf_counter()
    sample = [dock_one(*rows[int(i)], vina_args)
              for i in np.linspace(0, len(rows) - 1, SINGLE_CORE_SAMPLE, dtype=int)]
    sample_wall = perf_counter() - sample_t0
    for rec in sample:
        if rec['status'] != 'ok':
            print(f"FAILED single-core timing {rec['ligand_id']} ({rec['error_stage']}): {rec['error']}", file=sys.stderr, flush=True)

    scored = sum(r['status'] == 'ok' for r in records)
    sample_scored = sum(r['status'] == 'ok' for r in sample)
    cpu = sum(r['cpu_core_seconds'] for r in records)
    seeds = {r['vina_effective_seed'] for r in records if r['vina_effective_seed'] is not None}
    eval_metrics = evaluate_predictions(label_rows, records)
    summary = {
        'job_id': job_id, 'node': node, 'partition': os.environ['SLURM_JOB_PARTITION'],
        'cpu_cores': cores, 'vina_version': vina_version, 'environment': sys.prefix,
        'rdkit_version': rdBase.rdkitVersion, 'meeko_version': meeko.__version__,
        'receptor_pdb': '6TS6', 'receptor_source': str(source), 'receptor_source_url': STRUCTURE_URL,
        'box_ligand': 'NW5 A:307 (33 heavy atoms; centroid only)', 'box_center': center, 'box_size': BOX_SIZE,
        'receptor_preparation': 'Protein chain A only; blank/A altloc; strip input hydrogen, water and all HETATM. PDBFixer repairs missing heavy atoms/OXT without adding residues; Meeko adds H and assigns protonation/atom types/charges from residue templates.',
        'receptor_repaired_atoms': repaired,
        'ligand_preparation': 'CSV SMILES only; preserve input formal charges and tautomer, add H with RDKit, ETKDGv3, MMFF94 (UFF if MMFF94 parameters unavailable), Meeko PDBQT.',
        'exhaustiveness': EXHAUSTIVENESS, 'seed': SEED,
        'distinct_vina_effective_seeds': len(seeds),
        'total_ligands': len(rows), 'failed_count': len(rows) - scored, 'coverage': scored / len(rows),
        'wall_seconds': wall, 'receptor_wall_seconds': receptor_wall, 'steady_wall_seconds': steady_wall,
        'cpu_core_seconds_per_mol': rate(cpu, scored)['seconds_per_mol'],
        'wall_seconds_per_mol': rate(wall, scored)['seconds_per_mol'],
        'throughput': {
            'steady_multicore': rate(steady_wall, scored), 'end_to_end_multicore': rate(wall, scored),
            'single_core_measured': rate(sample_wall, sample_scored), 'cpu_core_work': rate(cpu, scored),
        },
        'single_core_sample_wall_seconds': sample_wall,
        'single_core_sample_ids': [r['ligand_id'] for r in sample],
        'single_core_sample_failed_count': len(sample) - sample_scored,
        'metrics': eval_metrics,
        'remote_results': str(out_dir),
        'information_asymmetry': 'Vina uses a 6TS6 (1.33 A) holo crystal receptor and a known binding-site center from its co-crystallized inhibitor NW5:307. Boltz-2 predicts from sequence + MSA and ligand SMILES without any crystal structure or pocket coordinates.',
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Vina coverage: {scored}/{len(rows)}, failed={len(rows) - scored}; multicore wall={wall:.3f}s, serial sample wall={sample_wall:.3f}s', flush=True)
    print('Metrics:', json.dumps(eval_metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
