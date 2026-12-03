"""Render two cleanly decoupled, restrained academic 3D visualization suites:

  Story 1 — Pure Diffusion Sampler Wall-Clock (ZERO trunk-waiting frames):
    All 3 methods start diffusing simultaneously at t_diff = 0.00 s:
      - Stock Boltz-2 (200 steps, 9.85 s, 1.0x)
      - DPM-2M 16     (16 steps,  0.43 s, 22.9x)
      - DPM-2M 8      (8 steps,   0.21 s, 47.8x)
    Outputs:
      - viz/story1_diffusion_1x.mp4
      - viz/story1_diffusion_0.5x.mp4
      - viz/story1_diffusion_1x.gif
      - viz/story1_diffusion_snapshots.png

  Story 2 — Pure Pairformer Recycling Comparison (step-synchronized, ZERO waiting):
    Fixed DPM-2M 16 sampler, comparing Trunk recycling counts side-by-side:
      - rec=0 (Trunk 0.47 s, 3.7x trunk)
      - rec=1 (Trunk 0.89 s, 1.9x trunk)
      - rec=3 (Trunk 1.72 s, 1.0x trunk)
    Outputs:
      - viz/story2_recycling_sync.mp4
      - viz/story2_recycling_sync.gif
      - viz/story2_recycling_snapshots.png
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import numpy as np
import pymol

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd  # noqa: E402

FONT_BOLD = "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"

TILE_W, TILE_H = 440, 400


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = q_mean - p_mean @ R
    return R, t


def rmsd(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((A - B) ** 2, axis=-1))))


def get_pymol_perm_and_masks(cif_path: Path, x_final: np.ndarray):
    cmd.reinitialize()
    cmd.load(str(cif_path), "tmp")
    n = cmd.count_atoms("tmp")
    assert n == len(x_final), (n, len(x_final))
    cif_xyz = np.asarray(cmd.get_coords("tmp", 1), dtype=np.float64)
    ca_flags, lig_flags = [], []
    cmd.iterate("tmp", "ca_flags.append(type == 'ATOM' and name == 'CA')", space={"ca_flags": ca_flags})
    cmd.iterate("tmp", "lig_flags.append(type == 'HETATM')", space={"lig_flags": lig_flags})
    cmd.reinitialize()
    dmat = np.linalg.norm(cif_xyz[:, None, :] - x_final[None, :, :], axis=-1)
    perm = np.argmin(dmat, axis=1)
    assert float(dmat[np.arange(n), perm].max()) < 1e-3
    return perm, np.asarray(ca_flags, dtype=bool), np.asarray(lig_flags, dtype=bool)


def load_trajectory(traj_dir: Path, cfg_name: str, ref_coords: np.ndarray,
                    ca_ref: np.ndarray, lig_ref: np.ndarray):
    data = np.load(traj_dir / f"{cfg_name}.npz")
    xt_data = np.load(traj_dir / f"xt_{cfg_name}.npz")

    x0_raw = data["x0_hat"].astype(np.float64)
    xt_raw = xt_data["xt"].astype(np.float64)
    xf_raw = data["x_final"].astype(np.float64)
    sigmas = data["sigmas"].astype(np.float64)
    step_wall = data["step_wall_s"].astype(np.float64)
    trunk_s = float(data["trunk_wall_s"])
    diff_s = float(data["diffusion_wall_s"])
    orig_total = int(data["orig_total_steps"]) if "orig_total_steps" in data else len(sigmas)
    step_indices = data["step_indices"].astype(int).tolist() if "step_indices" in data else list(range(len(sigmas)))

    perm, ca_mask, lig_mask = get_pymol_perm_and_masks(traj_dir / f"{cfg_name}.cif", xf_raw)
    x0 = x0_raw[:, perm, :]
    xt = xt_raw[:, perm, :]
    xf = xf_raw[perm, :]

    xt_ext = np.concatenate([xt, xf[None]], axis=0)
    x0_ext = np.concatenate([x0, xf[None]], axis=0)
    sig_ext = np.concatenate([sigmas, [0.0]])
    wall_ext = np.concatenate([step_wall, [diff_s]])

    ref_ca = ref_coords[ca_ref]
    ref_lig = ref_coords[lig_ref]

    aligned_xt = np.empty_like(xt_ext, dtype=np.float32)
    meta = []
    for i in range(len(xt_ext)):
        R, t = kabsch_align(x0_ext[i][ca_mask], ref_ca)
        xt_al = xt_ext[i] @ R + t
        aligned_xt[i] = xt_al.astype(np.float32)
        meta.append({
            "idx": i,
            "is_final": (i == len(xt_ext) - 1),
            "step": int(step_indices[i]) + 1 if i < len(sigmas) else orig_total,
            "total_steps": orig_total,
            "sigma": float(sig_ext[i]),
            "diff_wall_s": float(wall_ext[i]),
            "lig_rmsd_A": rmsd(xt_al[lig_mask], ref_lig),
            "prot_rmsd_A": rmsd(xt_al[ca_mask], ref_ca),
        })

    return {
        "frames_xt": aligned_xt,
        "meta": meta,
        "trunk_s": trunk_s,
        "diff_s": diff_s,
    }


def setup_scene(ref_cif: Path, dyn_cif: Path, lig_color: str):
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)

    cmd.load(str(ref_cif), "ref")
    cmd.load(str(dyn_cif), "dyn")
    assert cmd.count_atoms("ref") > 0 and cmd.count_atoms("dyn") > 0
    cmd.hide("everything", "all")

    cmd.select("ref_prot", "ref and polymer")
    cmd.select("ref_lig", "ref and not polymer")

    cmd.show("cartoon", "ref_prot")
    cmd.color("grey88", "ref_prot")
    cmd.set("cartoon_transparency", 0.80, "ref_prot")

    cmd.show("lines", "ref_lig")
    cmd.color("grey65", "ref_lig")
    cmd.set("line_width", 1.5, "ref_lig")

    cmd.select("dyn_prot", "dyn and polymer")
    cmd.select("dyn_ca", "dyn and polymer and name CA")
    cmd.select("dyn_lig", "dyn and not polymer")

    cmd.color("slate", "dyn_prot")
    cmd.set("cartoon_transparency", 0.15, "dyn_prot")
    cmd.set("ribbon_color", "slate", "dyn_prot")

    cmd.color(lig_color, "dyn_lig and elem C")
    cmd.color("red", "dyn_lig and elem O")
    cmd.color("blue", "dyn_lig and elem N")
    cmd.color("green", "dyn_lig and elem Cl")
    cmd.color("palecyan", "dyn_lig and elem F")
    cmd.color("yellow", "dyn_lig and elem S")

    cmd.orient("ref_prot")
    cmd.center("ref_lig")
    cmd.zoom("ref_prot", buffer=-1.0)
    return cmd.get_view()


def render_state(coords_xt: np.ndarray, sigma: float, view, out_png: Path):
    cmd.load_coords(coords_xt, "dyn", state=1)
    if sigma > 8.0:
        cmd.hide("cartoon", "dyn_prot")
        cmd.hide("ribbon", "dyn_prot")
        cmd.show("spheres", "dyn_ca")
        cmd.set("sphere_scale", 0.45, "dyn_ca")
        cmd.set("sphere_transparency", 0.40, "dyn_ca")
        cmd.hide("sticks", "dyn_lig")
        cmd.show("spheres", "dyn_lig")
        cmd.set("sphere_scale", 0.55, "dyn_lig")
        cmd.set("sphere_transparency", 0.0, "dyn_lig")
    elif sigma > 1.8:
        cmd.hide("spheres", "dyn_ca")
        cmd.hide("cartoon", "dyn_prot")
        cmd.show("ribbon", "dyn_prot")
        cmd.set("ribbon_width", 2.6)
        cmd.show("spheres", "dyn_lig")
        cmd.show("sticks", "dyn_lig")
        cmd.set("sphere_scale", 0.28, "dyn_lig")
        cmd.set("stick_radius", 0.18, "dyn_lig")
    else:
        cmd.hide("spheres", "dyn_ca")
        cmd.hide("ribbon", "dyn_prot")
        cmd.show("cartoon", "dyn_prot")
        cmd.hide("spheres", "dyn_lig")
        cmd.show("sticks", "dyn_lig")
        cmd.set("stick_radius", 0.28, "dyn_lig")
    cmd.set_view(view)
    cmd.png(str(out_png), width=TILE_W, height=TILE_H, dpi=115, ray=1)


def compose_tile(raw_png: Path, out_png: Path, title: str, subtitle: str,
                 accent: str, status_line: str, sub_line: str):
    top_h, bot_h = 56, 48
    total_h = top_h + TILE_H + bot_h
    subprocess.run([
        "magick",
        "-size", f"{TILE_W}x{total_h}", "xc:white",
        "-fill", accent, "-draw", f"rectangle 0,0 {TILE_W},3",
        "-fill", "#E2E8F0", "-draw", f"rectangle {TILE_W-1},0 {TILE_W},{total_h}",
        str(raw_png), "-geometry", f"+0+{top_h}", "-composite",
        "-font", FONT_BOLD, "-pointsize", "17", "-fill", "#1A202C",
        "-gravity", "North", "-annotate", "+0+10", title,
        "-font", FONT_REG, "-pointsize", "13", "-fill", "#4A5568",
        "-gravity", "North", "-annotate", "+0+32", subtitle,
        "-fill", "#EDF2F7", "-draw", f"rectangle 18,{top_h+TILE_H} {TILE_W-18},{top_h+TILE_H+1}",
        "-font", FONT_BOLD, "-pointsize", "14", "-fill", "#2D3748",
        "-gravity", "South", "-annotate", "+0+25", status_line,
        "-font", FONT_REG, "-pointsize", "12", "-fill", "#718096",
        "-gravity", "South", "-annotate", "+0+7", sub_line,
        str(out_png),
    ], check=True)


def compose_row_with_header(tiles: list[Path], out_png: Path, left_label: str,
                            frac: float, right_label: str):
    row_tmp = out_png.with_suffix(".row.png")
    subprocess.run(["magick", *[str(p) for p in tiles], "+append", str(row_tmp)], check=True)
    w_total = TILE_W * len(tiles)
    h_row = 56 + TILE_H + 48
    hdr_h = 54
    bar_x0, bar_x1 = 230, w_total - 270
    bar_fill = int(bar_x0 + (bar_x1 - bar_x0) * min(1.0, max(0.0, frac)))
    subprocess.run([
        "magick",
        "-size", f"{w_total}x{hdr_h + h_row}", "xc:white",
        str(row_tmp), "-geometry", f"+0+{hdr_h}", "-composite",
        "-fill", "#CBD5E0", "-draw", f"rectangle 0,{hdr_h-1} {w_total},{hdr_h}",
        "-font", FONT_BOLD, "-pointsize", "19", "-fill", "#1A202C",
        "-gravity", "NorthWest", "-annotate", "+20+16", left_label,
        "-fill", "#E2E8F0", "-draw", f"rectangle {bar_x0},24 {bar_x1},30",
        "-fill", "#2D3748", "-draw", f"rectangle {bar_x0},24 {bar_fill},30",
        "-font", FONT_REG, "-pointsize", "13", "-fill", "#4A5568",
        "-gravity", "NorthEast", "-annotate", "+20+19", right_label,
        str(out_png),
    ], check=True)
    row_tmp.unlink()


def encode_mp4_and_gif(frame_dir: Path, mp4_path: Path, gif_path: Path,
                       mp4_fps: float, gif_fps: float, gif_width: int = 1200):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(mp4_fps), "-i", str(frame_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        str(mp4_path),
    ], check=True)
    if gif_path is not None:
        pal = frame_dir / "pal.png"
        vf = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_path),
            "-vf", f"{vf},palettegen=stats_mode=diff", str(pal),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4_path), "-i", str(pal),
            "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", type=Path, default=Path("results/traj_fxia56"))
    ap.add_argument("--out-dir", type=Path, default=Path("viz"))
    args = ap.parse_args()

    traj_dir = args.traj_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_cfg = "stock_200_rec3"
    ref_cif = traj_dir / f"{ref_cfg}.cif"
    ref_npz = np.load(traj_dir / f"{ref_cfg}.npz")
    ref_xf = ref_npz["x_final"].astype(np.float64)
    ref_perm, ca_ref, lig_ref = get_pymol_perm_and_masks(ref_cif, ref_xf)
    ref_coords = ref_xf[ref_perm, :]

    all_cfgs = [
        ("stock_200_rec3", "tv_orange"),
        ("dpm2m_16_rec3",  "teal"),
        ("dpm2m_16_rec1",  "marine"),
        ("dpm2m_16_rec0",  "purple"),
        ("dpm2m_8_rec0",   "warmpink"),
    ]
    trajs = {c: load_trajectory(traj_dir, c, ref_coords, ca_ref, lig_ref) for c, _ in all_cfgs}

    # Remove one-time cold JIT spike on steps 0..4 of the very first run (stock_200_rec3)
    # using its exact measured steady-state per-step slope from steps 9..199 (27.55 ms/step).
    s_tr = trajs["stock_200_rec3"]
    s_meta = s_tr["meta"]
    # Steady slope from step index 2 (step 10) to second-to-last (step 200)
    dt_per_step = (s_meta[-2]["diff_wall_s"] - s_meta[2]["diff_wall_s"]) / (s_meta[-2]["step"] - s_meta[2]["step"])
    steady_diff_s = dt_per_step * s_meta[-1]["total_steps"]
    s_tr["diff_s"] = steady_diff_s
    for m in s_meta:
        m["diff_wall_s"] = steady_diff_s if m["is_final"] else dt_per_step * m["step"]

    shared_view = setup_scene(ref_cif, ref_cif, "tv_orange")

    with tempfile.TemporaryDirectory(prefix="boltz2-stories-") as tmp_str:
        tmp = Path(tmp_str)
        raw_cache = {}
        for cfg_name, lig_color in all_cfgs:
            tr = trajs[cfg_name]
            setup_scene(ref_cif, traj_dir / f"{cfg_name}.cif", lig_color)
            cmd.set_view(shared_view)
            cdir = tmp / cfg_name
            cdir.mkdir(parents=True, exist_ok=True)
            for i, m in enumerate(tr["meta"]):
                p = cdir / f"s_{i:03d}.png"
                render_state(tr["frames_xt"][i], m["sigma"], shared_view, p)
                raw_cache[(cfg_name, i)] = p
            print(f"[STORY] Rendered {len(tr['meta'])} states for {cfg_name}", flush=True)

        # =====================================================================
        # STORY 1: Pure Diffusion Wall-Clock (all start at t_diff = 0.00 s!)
        # =====================================================================
        t_diff_max = trajs["stock_200_rec3"]["diff_s"]
        d16_s = trajs["dpm2m_16_rec3"]["diff_s"]
        d8_s = trajs["dpm2m_8_rec0"]["diff_s"]
        s1_specs = [
            ("stock_200_rec3", "Stock Boltz-2", f"200 steps · SDE ({t_diff_max:.2f} s · 1.0x)",               "#C05621"),
            ("dpm2m_16_rec3",  "DPM-2M 16",     f"16 steps · ODE ({d16_s:.2f} s · {t_diff_max/d16_s:.1f}x)",  "#2C7A7B"),
            ("dpm2m_8_rec0",   "DPM-2M 8",      f"8 steps · ODE ({d8_s:.2f} s · {t_diff_max/d8_s:.1f}x)",     "#B83280"),
        ]
        s1_tile_cache = {}

        def get_s1_tile(cfg_name, title, subtitle, accent, t_diff: float) -> Path:
            tr = trajs[cfg_name]
            if t_diff >= tr["diff_s"] - 1e-6:
                m = tr["meta"][-1]
                key = (cfg_name, "done")
                status = f"Done at {tr['diff_s']:.2f} s"
                sub = f"Lig RMSD {m['lig_rmsd_A']:.2f} A · Prot CA {m['prot_rmsd_A']:.2f} A"
            else:
                m = tr["meta"][0]
                for cand in tr["meta"]:
                    if cand["diff_wall_s"] <= t_diff + 1e-6:
                        m = cand
                key = (cfg_name, m["idx"])
                sig_s = f"{m['sigma']:.1f}" if m["sigma"] >= 10 else f"{m['sigma']:.2f}"
                status = f"Step {m['step']}/{m['total_steps']} (sigma={sig_s})"
                lig_s = f"{m['lig_rmsd_A']:.1f}" if m["lig_rmsd_A"] >= 10 else f"{m['lig_rmsd_A']:.2f}"
                sub = f"Lig RMSD {lig_s} A · Prot CA {m['prot_rmsd_A']:.1f} A"
            if key not in s1_tile_cache:
                out_t = tmp / f"s1_{cfg_name}_{key[1]}.png"
                compose_tile(raw_cache[(cfg_name, m["idx"])], out_t, title, subtitle, accent, status, sub)
                s1_tile_cache[key] = out_t
            return s1_tile_cache[key]

        t_diff_max = trajs["stock_200_rec3"]["diff_s"]

        # 1.0x real-time diffusion MP4 + GIF (25 fps, ~10s + 2s hold)
        fps = 25
        s1_1x_dir = tmp / "s1_1x"
        s1_1x_dir.mkdir(parents=True, exist_ok=True)
        n1 = int(np.ceil(t_diff_max * fps)) + 1
        ts1 = [min(t_diff_max, k / fps) for k in range(n1)] + [t_diff_max] * (fps * 2)
        for k, td in enumerate(ts1):
            tiles = [get_s1_tile(c, ttl, sub, acc, td) for c, ttl, sub, acc in s1_specs]
            compose_row_with_header(tiles, s1_1x_dir / f"f_{k:04d}.png",
                                    f"t_diff = {td:4.2f} s", td / t_diff_max,
                                    "Diffusion-Only · A800 1.0x Real-Time")
        encode_mp4_and_gif(s1_1x_dir, out_dir / "story1_diffusion_1x.mp4",
                           out_dir / "story1_diffusion_1x.gif", mp4_fps=fps, gif_fps=10)
        print("[STORY] Wrote story1_diffusion_1x.{mp4,gif}", flush=True)

        # 0.5x linear slow-motion diffusion MP4 (dt = 0.02s -> every DPM step crystal clear)
        s1_05_dir = tmp / "s1_05x"
        s1_05_dir.mkdir(parents=True, exist_ok=True)
        dt05 = 0.02
        n05 = int(np.ceil(t_diff_max / dt05)) + 1
        ts05 = [min(t_diff_max, k * dt05) for k in range(n05)] + [t_diff_max] * (fps * 2)
        for k, td in enumerate(ts05):
            tiles = [get_s1_tile(c, ttl, sub, acc, td) for c, ttl, sub, acc in s1_specs]
            compose_row_with_header(tiles, s1_05_dir / f"f_{k:04d}.png",
                                    f"t_diff = {td:4.2f} s", td / t_diff_max,
                                    "Diffusion-Only · A800 0.5x Linear Slow-Mo")
        encode_mp4_and_gif(s1_05_dir, out_dir / "story1_diffusion_0.5x.mp4",
                           None, mp4_fps=fps, gif_fps=10)
        print("[STORY] Wrote story1_diffusion_0.5x.mp4", flush=True)

        # Story 1 snapshots (4 key diffusion timestamps)
        s1_snaps = []
        for i_s, td in enumerate([0.14, 0.43, 3.80, t_diff_max]):
            tiles = [get_s1_tile(c, ttl, sub, acc, td) for c, ttl, sub, acc in s1_specs]
            rp = tmp / f"s1_snap_{i_s}.png"
            compose_row_with_header(tiles, rp, f"t_diff = {td:4.2f} s", td / t_diff_max,
                                    f"Diffusion Snapshot {i_s+1}/4")
            s1_snaps.append(str(rp))
        subprocess.run(["magick", *s1_snaps, "-append", str(out_dir / "story1_diffusion_snapshots.png")], check=True)
        print("[STORY] Wrote story1_diffusion_snapshots.png", flush=True)

        # =====================================================================
        # STORY 2: Pure Pairformer Recycling Comparison (step-synchronized 1..16)
        # =====================================================================
        s2_specs = [
            ("dpm2m_16_rec0", "Recycling = 0", "Trunk 0.47 s (3.7x) · DPM-2M 16", "#6B46C1"),
            ("dpm2m_16_rec1", "Recycling = 1", "Trunk 0.89 s (1.9x) · DPM-2M 16", "#2B6CB0"),
            ("dpm2m_16_rec3", "Recycling = 3", "Trunk 1.72 s (1.0x) · DPM-2M 16", "#2C7A7B"),
        ]
        s2_dir = tmp / "s2_sync"
        s2_dir.mkdir(parents=True, exist_ok=True)
        n_steps_s2 = len(trajs["dpm2m_16_rec3"]["meta"])  # 17 (steps 1..16 + final)
        step_seq = list(range(n_steps_s2)) + [n_steps_s2 - 1] * 6

        s2_tile_cache = {}

        def get_s2_tile(cfg_name, title, subtitle, accent, idx: int) -> Path:
            key = (cfg_name, idx)
            if key not in s2_tile_cache:
                m = trajs[cfg_name]["meta"][idx]
                if m["is_final"]:
                    status = "Final Structure"
                    sub = f"Lig RMSD {m['lig_rmsd_A']:.2f} A · Prot CA {m['prot_rmsd_A']:.2f} A"
                else:
                    sig_s = f"{m['sigma']:.1f}" if m["sigma"] >= 10 else f"{m['sigma']:.2f}"
                    status = f"Step {m['step']}/16 (sigma={sig_s})"
                    lig_s = f"{m['lig_rmsd_A']:.1f}" if m["lig_rmsd_A"] >= 10 else f"{m['lig_rmsd_A']:.2f}"
                    sub = f"Lig RMSD {lig_s} A · Prot CA {m['prot_rmsd_A']:.1f} A"
                out_t = tmp / f"s2_{cfg_name}_{idx}.png"
                compose_tile(raw_cache[(cfg_name, idx)], out_t, title, subtitle, accent, status, sub)
                s2_tile_cache[key] = out_t
            return s2_tile_cache[key]

        for k, idx in enumerate(step_seq):
            m_ref = trajs["dpm2m_16_rec3"]["meta"][idx]
            left_lbl = "Final (sigma = 0.00)" if m_ref["is_final"] else f"Step {m_ref['step']:2d} / 16"
            tiles = [get_s2_tile(c, ttl, sub, acc, idx) for c, ttl, sub, acc in s2_specs]
            compose_row_with_header(tiles, s2_dir / f"f_{k:04d}.png",
                                    left_lbl, idx / (n_steps_s2 - 1),
                                    "Pairformer Recycling · Step-Synchronized")
        encode_mp4_and_gif(s2_dir, out_dir / "story2_recycling_sync.mp4",
                           out_dir / "story2_recycling_sync.gif", mp4_fps=3.5, gif_fps=3.5)
        print("[STORY] Wrote story2_recycling_sync.{mp4,gif}", flush=True)

        # Story 2 snapshots (4 key decoding steps)
        s2_snaps = []
        for i_s, idx in enumerate([5, 8, 11, n_steps_s2 - 1]):
            m_ref = trajs["dpm2m_16_rec3"]["meta"][idx]
            left_lbl = "Final (sigma = 0.00)" if m_ref["is_final"] else f"Step {m_ref['step']:2d} / 16"
            tiles = [get_s2_tile(c, ttl, sub, acc, idx) for c, ttl, sub, acc in s2_specs]
            rp = tmp / f"s2_snap_{i_s}.png"
            compose_row_with_header(tiles, rp, left_lbl, idx / (n_steps_s2 - 1),
                                    f"Recycling Snapshot {i_s+1}/4")
            s2_snaps.append(str(rp))
        subprocess.run(["magick", *s2_snaps, "-append", str(out_dir / "story2_recycling_snapshots.png")], check=True)
        print("[STORY] Wrote story2_recycling_snapshots.png", flush=True)

    cmd.quit()
    print("[STORY] All decoupled Story 1 & Story 2 assets generated!", flush=True)


if __name__ == "__main__":
    main()
