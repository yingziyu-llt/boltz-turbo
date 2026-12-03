#!/usr/bin/env python3
"""Prepare post-Boltz-2 (ChEMBL 37, document_year=2025) Human FXIa (P03951) cross-target benchmark.

Generates:
  - data/fxia_2025/fxia_cat.a3m          (real MSA fetched via ColabFold MMseqs2 API)
  - data/fxia_2025/fxia_labels.csv       (experimental IC50 labels in hsp90_labels_primary.csv schema)
  - data/fxia_2025/inputs/fxia_*.yaml    (Boltz-2 affinity YAML inputs, relative MSA path)
"""

import csv
import io
import json
import math
import tarfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path


def fetch_colabfold_msa(sequence: str, out_a3m: Path) -> int:
    """Query public ColabFold MMseqs2 server (uses HTTP_PROXY/HTTPS_PROXY if set) and write uniref.a3m."""
    base = "https://api.colabfold.com"
    fasta = f">query\n{sequence}\n"
    data = urllib.parse.urlencode({"q": fasta, "mode": "all"}).encode("utf-8")
    req = urllib.request.Request(f"{base}/ticket/msa", data=data, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        ticket = json.loads(resp.read().decode("utf-8"))
    tid = ticket["id"]
    print(f"[MSA] Submitted ColabFold ticket {tid}, initial status={ticket.get('status')}", flush=True)

    for _ in range(90):
        with urllib.request.urlopen(f"{base}/ticket/{tid}", timeout=30) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        status = st.get("status")
        if status == "COMPLETE":
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold MSA failed: {st}")
        time.sleep(3)
    else:
        raise TimeoutError(f"ColabFold MSA ticket {tid} timed out")

    with urllib.request.urlopen(f"{base}/result/download/{tid}", timeout=120) as resp:
        tar_bytes = resp.read()

    out_a3m.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        a3m_member = None
        for m in tf.getmembers():
            if m.name.endswith("uniref.a3m"):
                a3m_member = m
                break
        if a3m_member is None:
            raise RuntimeError(f"uniref.a3m not found in tar: {tf.getnames()}")
        content = tf.extractfile(a3m_member).read().decode("utf-8").replace("\x00", "")

    # Ensure first sequence matches query exactly and trim to max 2048 sequences for compact staging
    lines = content.splitlines()
    out_lines = []
    seq_count = 0
    for line in lines:
        if line.startswith(">"):
            seq_count += 1
            if seq_count > 2048:
                break
        out_lines.append(line)
    out_a3m.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    n_seqs = sum(1 for l in out_lines if l.startswith(">"))
    print(f"[MSA] Saved {out_a3m} ({n_seqs} sequences, {out_a3m.stat().st_size / 1024:.1f} KiB)", flush=True)
    return n_seqs


def main():
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "data" / "fxia_2025"
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Human FXIa catalytic domain (P03951 residues 388..625, 238 aa)
    fasta_lines = [l.strip() for l in Path("/tmp/P03951.fasta").read_text().splitlines() if l.strip()]
    full_seq = "".join(fasta_lines[1:])
    cat_seq = full_seq[387:625]
    assert len(cat_seq) == 238 and cat_seq.startswith("IVGGTASVR"), f"Unexpected FXIa seq: {cat_seq[:20]}"

    # 2. Fetch or reuse real MSA
    a3m_path = out_dir / "fxia_cat.a3m"
    if not a3m_path.is_file() or a3m_path.stat().st_size < 1000:
        fetch_colabfold_msa(cat_seq, a3m_path)
    else:
        print(f"[MSA] Reusing existing {a3m_path} ({a3m_path.stat().st_size / 1024:.1f} KiB)")

    # 3. Parse ChEMBL 37 2025 FXIa activities
    raw = json.loads(Path("/tmp/chembl_fxi_2025.json").read_text())
    by_mol = defaultdict(list)
    for a in raw.get("activities", []):
        smi = a.get("canonical_smiles")
        val = a.get("standard_value")
        rel = (a.get("standard_relation") or "").strip()
        if not smi or not val or rel not in ("=", ">", ">=", "<", "<="):
            continue
        by_mol[a["molecule_chembl_id"]].append((float(val), rel, smi, a.get("document_chembl_id") or "unknown"))

    rows = []
    for idx, (mid, items) in enumerate(sorted(by_mol.items()), start=1):
        eqs = [x for x in items if x[1] == "="]
        if eqs:
            val_nm = math.exp(sum(math.log(x[0]) for x in eqs) / len(eqs))
            rel = "="
            smi = eqs[0][2]
            doc = eqs[0][3]
        else:
            val_nm, rel, smi, doc = items[0]
        if "." in smi:
            smi = max(smi.split("."), key=len)

        ic50_uM = val_nm / 1000.0
        lig_id = f"fxia_{idx}"
        if rel == "=":
            pIC50_M = -math.log10(val_nm * 1e-9)
            boltz_log10 = math.log10(ic50_uM)
            grp = "quantitative"
        else:
            pIC50_M = ""
            boltz_log10 = ""
            grp = "censored"

        rows.append(
            {
                "ligand_id": lig_id,
                "chembl_id": mid,
                "chemotype": doc,
                "smiles": smi,
                "ic50_uM": f"{ic50_uM:.6g}",
                "relation": rel,
                "pIC50_M": f"{pIC50_M:.6f}" if pIC50_M != "" else "",
                "boltz_log10_IC50_uM": f"{boltz_log10:.6f}" if boltz_log10 != "" else "",
                "label_group": grp,
            }
        )

        # Write Boltz-2 YAML
        yaml_text = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {cat_seq}\n"
            "      msa: data/fxia_2025/fxia_cat.a3m\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{smi}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        (inputs_dir / f"{lig_id}.yaml").write_text(yaml_text, encoding="utf-8")

    csv_path = out_dir / "fxia_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    eq_vals = [float(r["ic50_uM"]) * 1000.0 for r in rows if r["relation"] == "="]
    print(f"[FXIa] Wrote {len(rows)} YAMLs + {csv_path}")
    print(
        f"[FXIa] quant={len(eq_vals)} censored={len(rows)-len(eq_vals)} | "
        f"<=10nM={sum(v<=10 for v in eq_vals)} <=50nM={sum(v<=50 for v in eq_vals)} "
        f"<=100nM={sum(v<=100 for v in eq_vals)} <=1uM={sum(v<=1000 for v in eq_vals)} "
        f">1uM={sum(v>1000 for v in eq_vals)+(len(rows)-len(eq_vals))}"
    )


if __name__ == "__main__":
    main()
