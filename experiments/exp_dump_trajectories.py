"""Capture full per-step diffusion denoising trajectories (x_0_hat and x_t) for
comparing stock vs DPM-Solver++ 2M and different recycling counts (rec=0, 1, 3).

Outputs per-config compressed .npz files containing:
  - x0_hat: [T, N_atoms, 3] float32 (denoised prediction at every step)
  - xt:     [T, N_atoms, 3] float32 (noisy state entering denoiser at every step)
  - x_final:[N_atoms, 3]    float32 (final sample_atom_coords)
  - sigmas: [T]             float32
  - step_wall_s: [T]        float32 (seconds since diffusion start)
  - ligand_mask: [N_atoms]  bool
  - trunk_wall_s: float32   (seconds spent in Pairformer/MSA trunk before diffusion)
  - diffusion_wall_s: float32
plus the final mmCIF file (exact atom ordering verified against N_atoms).
"""
import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import boltz.main as main

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from exp_resident_compare import (  # noqa: E402
    ResidentBoltzRunner,
    make_ode_sampler,
    seed_all,
)

TRAJ_CONFIGS = {
    "stock_200_rec3": dict(
        label_zh="原版 Stock 200步 (rec=3)",
        structure_method="stock", structure_schedule="karras", structure_steps=200,
        structure_recycling=3, structure_samples=1,
        affinity_method="stock", affinity_schedule="karras", affinity_steps=16,
        affinity_recycling=1, affinity_samples=1,
    ),
    "dpm2m_16_rec3": dict(
        label_zh="DPM-2M 16步 (rec=3)",
        structure_method="dpm2m", structure_schedule="geometric", structure_steps=16,
        structure_recycling=3, structure_samples=1,
        affinity_method="dpm2m", affinity_schedule="geometric", affinity_steps=16,
        affinity_recycling=1, affinity_samples=1,
    ),
    "dpm2m_16_rec1": dict(
        label_zh="DPM-2M 16步 (rec=1)",
        structure_method="dpm2m", structure_schedule="geometric", structure_steps=16,
        structure_recycling=1, structure_samples=1,
        affinity_method="dpm2m", affinity_schedule="geometric", affinity_steps=16,
        affinity_recycling=1, affinity_samples=1,
    ),
    "dpm2m_16_rec0": dict(
        label_zh="DPM-2M 16步 (rec=0)",
        structure_method="dpm2m", structure_schedule="geometric", structure_steps=16,
        structure_recycling=0, structure_samples=1,
        affinity_method="dpm2m", affinity_schedule="geometric", affinity_steps=16,
        affinity_recycling=1, affinity_samples=1,
    ),
    "dpm2m_8_rec0": dict(
        label_zh="DPM-2M 8步极速哨兵 (rec=0)",
        structure_method="dpm2m", structure_schedule="geometric", structure_steps=8,
        structure_recycling=0, structure_samples=1,
        affinity_method="dpm2m", affinity_schedule="geometric", affinity_steps=8,
        affinity_recycling=0, affinity_samples=1,
    ),
}


def count_cif_atoms(cif_path: Path) -> int:
    from Bio.PDB import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("s", str(cif_path))
    return sum(1 for _ in struct.get_atoms())


def run_trajectory_capture(yaml_path: Path, out_dir: Path, config_names: list[str], seed: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)
    ligand_name = yaml_path.stem
    print(f"[TRAJ] target={yaml_path} out_dir={out_dir} configs={config_names} seed={seed}", flush=True)

    # Load structure checkpoint once and keep resident
    orig_predict = main.Trainer.predict
    orig_load = main.Boltz2.load_from_checkpoint
    model_cache = {}

    def cached_load(*a, **kw):
        ckpt_key = str(Path(a[0]).resolve())
        if ckpt_key in model_cache:
            entry = model_cache[ckpt_key]
            m = entry["model"]
            m._trainer = None
            m.predict_args = dict(kw.get("predict_args") or entry["default_predict_args"])
            m.steering_args = dict(kw.get("steering_args") or entry["default_steering_args"])
            if torch.cuda.is_available():
                m.cuda()
            m.eval()
            return m
        m = orig_load(*a, **kw)
        m.eval()
        model_cache[ckpt_key] = {
            "model": m,
            "default_predict_args": dict(getattr(m, "predict_args", {})),
            "default_steering_args": dict(getattr(m, "steering_args", {})),
        }
        return m

    main.Boltz2.load_from_checkpoint = cached_load

    manifest = {
        "ligand_name": ligand_name,
        "yaml": str(yaml_path),
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "runs": {},
    }

    try:
        for cfg_name in config_names:
            cfg = TRAJ_CONFIGS[cfg_name]
            cfg_out = out_dir / cfg_name
            cfg_out.mkdir(parents=True, exist_ok=True)
            captured = {
                "x0_hat": [],
                "xt": [],
                "sigmas": [],
                "step_wall_s": [],
                "x_final": None,
                "ligand_mask": None,
                "atom_pad_mask": None,
                "forward_start": None,
                "sample_start": None,
                "trunk_wall_s": None,
                "diffusion_wall_s": None,
            }

            @functools.wraps(orig_predict)
            def hooked_predict(trainer, model, *a, **kw):
                is_affinity = bool(getattr(model, "affinity_prediction", False))
                if is_affinity:
                    # Skip heavy affinity work or run fast; we only capture structure diffusion
                    model.predict_args = dict(getattr(model, "predict_args", {}))
                    model.predict_args["recycling_steps"] = 0
                    model.predict_args["sampling_steps"] = 4
                    model.predict_args["diffusion_samples"] = 1
                    return orig_predict(trainer, model, *a, **kw)

                diffusion = model.structure_module
                orig_forward = model.forward
                orig_sample = diffusion.sample
                orig_schedule = diffusion.sample_schedule
                orig_denoise = diffusion.preconditioned_network_forward
                orig_predict_args = dict(getattr(model, "predict_args", {}))
                orig_steering_args = dict(getattr(model, "steering_args", {}))

                method = cfg["structure_method"]
                steps = int(cfg["structure_steps"])
                recycling = int(cfg["structure_recycling"])
                model.predict_args = dict(orig_predict_args)
                model.predict_args["recycling_steps"] = recycling
                model.predict_args["sampling_steps"] = steps
                model.predict_args["diffusion_samples"] = 1
                if method == "dpm2m":
                    model.steering_args = dict(orig_steering_args)
                    for k in ("fk_steering", "physical_guidance_update", "contact_guidance_update"):
                        if k in model.steering_args:
                            model.steering_args[k] = False

                def recording_denoise(coords, sigma, network_condition_kwargs):
                    clean = orig_denoise(coords, sigma, network_condition_kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_now = time.perf_counter()
                    feats = network_condition_kwargs["feats"]
                    if captured["atom_pad_mask"] is None:
                        pad = feats["atom_pad_mask"][0].bool()
                        token_ids = feats["atom_to_token"][0].argmax(-1)
                        lig = (feats["mol_type"][0][token_ids] == 3) & pad
                        captured["atom_pad_mask"] = pad.detach().cpu().numpy()
                        captured["ligand_mask"] = lig[pad].detach().cpu().numpy()
                    pad_t = feats["atom_pad_mask"][0].bool()
                    captured["xt"].append(coords[0][pad_t].detach().float().cpu().numpy())
                    captured["x0_hat"].append(clean[0][pad_t].detach().float().cpu().numpy())
                    s_val = float(sigma.item()) if torch.is_tensor(sigma) else float(sigma)
                    captured["sigmas"].append(s_val)
                    captured["step_wall_s"].append(t_now - captured["sample_start"])
                    return clean

                diffusion.preconditioned_network_forward = recording_denoise

                if method == "dpm2m":
                    chosen_sample = make_ode_sampler(
                        diffusion, orig_schedule, recording_denoise,
                        solver="dpm2m", schedule_name="geometric",
                    )
                else:
                    chosen_sample = orig_sample

                def wrapped_sample(*sa, **skw):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    captured["sample_start"] = time.perf_counter()
                    if captured["forward_start"] is not None:
                        captured["trunk_wall_s"] = captured["sample_start"] - captured["forward_start"]
                    res = chosen_sample(*sa, **skw)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    captured["diffusion_wall_s"] = time.perf_counter() - captured["sample_start"]
                    pad_np = captured["atom_pad_mask"]
                    coords_final = res["sample_atom_coords"][0].detach().float().cpu().numpy()
                    captured["x_final"] = coords_final[pad_np]
                    return res

                def wrapped_forward(*fa, **fkw):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    captured["forward_start"] = time.perf_counter()
                    return orig_forward(*fa, **fkw)

                diffusion.sample = wrapped_sample
                model.forward = wrapped_forward
                try:
                    seed_all(seed)
                    return orig_predict(trainer, model, *a, **kw)
                finally:
                    model.forward = orig_forward
                    diffusion.sample = orig_sample
                    diffusion.sample_schedule = orig_schedule
                    diffusion.preconditioned_network_forward = orig_denoise
                    model.predict_args = orig_predict_args
                    model.steering_args = orig_steering_args

            main.Trainer.predict = hooked_predict
            try:
                seed_all(seed)
                main.predict.callback(
                    data=str(yaml_path),
                    out_dir=str(cfg_out),
                    cache=os.environ.get("BOLTZ_CACHE", str(Path("~/.boltz").expanduser())),
                    checkpoint=None,
                    devices=1,
                    accelerator="gpu",
                    recycling_steps=int(cfg["structure_recycling"]),
                    sampling_steps=int(cfg["structure_steps"]),
                    diffusion_samples=1,
                    max_parallel_samples=1,
                    step_scale=None,
                    write_full_pae=False,
                    write_full_pde=False,
                    output_format="mmcif",
                    num_workers=2,
                    override=True,
                    seed=seed,
                    use_msa_server=False,
                    msa_server_url="https://api.colabfold.com",
                    msa_pairing_strategy="greedy",
                    use_potentials=False,
                    model="boltz2",
                    method=None,
                    preprocessing_threads=2,
                    affinity_mw_correction=False,
                    sampling_steps_affinity=4,
                    diffusion_samples_affinity=1,
                    affinity_checkpoint=None,
                    max_msa_seqs=8192,
                    subsample_msa=False,
                    num_subsampled_msa=1024,
                    no_kernels=False,
                    write_embeddings=False,
                )
            finally:
                main.Trainer.predict = orig_predict

            cif_path = cfg_out / f"boltz_results_{ligand_name}" / "predictions" / ligand_name / f"{ligand_name}_model_0.cif"
            assert cif_path.is_file(), f"Missing CIF: {cif_path}"
            n_cif = count_cif_atoms(cif_path)
            x0_arr = np.stack(captured["x0_hat"], axis=0).astype(np.float32)
            xt_arr = np.stack(captured["xt"], axis=0).astype(np.float32)
            xf_arr = captured["x_final"].astype(np.float32)
            lig_mask = captured["ligand_mask"].astype(bool)
            assert xf_arr.shape[0] == n_cif, f"Atom count mismatch: npz={xf_arr.shape[0]} vs cif={n_cif}"

            npz_path = out_dir / f"{cfg_name}.npz"
            np.savez_compressed(
                npz_path,
                x0_hat=x0_arr,
                xt=xt_arr,
                x_final=xf_arr,
                sigmas=np.asarray(captured["sigmas"], dtype=np.float32),
                step_wall_s=np.asarray(captured["step_wall_s"], dtype=np.float32),
                ligand_mask=lig_mask,
                trunk_wall_s=np.float32(captured["trunk_wall_s"] or 0.0),
                diffusion_wall_s=np.float32(captured["diffusion_wall_s"] or 0.0),
            )
            # Copy final CIF next to npz for easy bundling
            dst_cif = out_dir / f"{cfg_name}.cif"
            dst_cif.write_text(cif_path.read_text())
            manifest["runs"][cfg_name] = {
                "label_zh": cfg["label_zh"],
                "method": cfg["structure_method"],
                "steps": int(cfg["structure_steps"]),
                "recorded_steps": int(x0_arr.shape[0]),
                "recycling": int(cfg["structure_recycling"]),
                "n_atoms": int(n_cif),
                "n_ligand_atoms": int(lig_mask.sum()),
                "trunk_wall_s": float(captured["trunk_wall_s"] or 0.0),
                "diffusion_wall_s": float(captured["diffusion_wall_s"] or 0.0),
                "npz": npz_path.name,
                "cif": dst_cif.name,
            }
            print(
                f"[TRAJ] {cfg_name}: recorded={x0_arr.shape[0]} steps, atoms={n_cif} (lig={int(lig_mask.sum())}), "
                f"trunk={captured['trunk_wall_s']:.2f}s, diff={captured['diffusion_wall_s']:.2f}s -> {npz_path.name}",
                flush=True,
            )
    finally:
        main.Boltz2.load_from_checkpoint = orig_load

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"[DONE] Wrote {out_dir / 'manifest.json'}", flush=True)


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", type=Path, default=REPO_ROOT / "data/fxia_2025/inputs/fxia_56.yaml")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/traj_fxia56")
    ap.add_argument("--configs", nargs="+", default=list(TRAJ_CONFIGS.keys()))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_trajectory_capture(args.yaml.resolve(), args.out_dir.resolve(), args.configs, args.seed)


if __name__ == "__main__":
    main_cli()
