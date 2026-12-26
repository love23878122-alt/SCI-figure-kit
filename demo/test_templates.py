"""Self-test for make_template.py: xy_plot (line, scatter, line_marker), dual_y, mapping_2d, mapping_3d."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
PY = sys.executable


def make_synthetic_inputs(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. J-V curve (PSC)
    v = np.linspace(-0.1, 1.22, 133)
    j_ctrl = 24.5 * (1 - np.exp((v - 1.12) / 0.08))
    j_mod = 25.3 * (1 - np.exp((v - 1.18) / 0.065))
    pd.DataFrame({"Voltage (V)": v, "Control": j_ctrl, "MeO-2PACz": j_mod}).to_csv(d / "jv.csv", index=False)

    # 2. Light intensity scatter (PD, log-log)
    p_in = np.geomspace(0.01, 100.0, 12)
    j_ph = 0.42 * (p_in ** 0.96) * (1 + rng.normal(0, 0.03, size=len(p_in)))
    pd.DataFrame({"Light intensity": p_in, "Device A": j_ph, "Device B": 0.25 * (p_in ** 0.88)}).to_csv(
        d / "light_intensity.csv", index=False)

    # 3. EQE + Integrated Jsc (dual_y)
    wl = np.arange(300, 860, 5)
    eqe = 88.0 / (1 + np.exp((wl - 800) / 10.0)) * (1 - 0.15 * np.exp(-((wl - 350) / 40.0) ** 2))
    jsc_int = np.cumsum(eqe * 0.0022)
    pd.DataFrame({"Wavelength (nm)": wl, "EQE (%)": eqe, "Integrated Jsc": jsc_int}).to_csv(
        d / "eqe_jsc.csv", index=False)

    # 4. 2D Mapping (x, y, z table)
    xs = np.linspace(0, 10, 21)
    ys = np.linspace(0, 10, 21)
    rows = []
    for y in ys:
        for x in xs:
            z = 18.0 + 4.0 * np.exp(-((x - 5.0) ** 2 + (y - 5.0) ** 2) / 12.0) + rng.normal(0, 0.2)
            rows.append((x, y, z))
    pd.DataFrame(rows, columns=["X (um)", "Y (um)", "PLQY (%)"]).to_csv(d / "map_xyz.csv", index=False)

    # 5. 3D Waterfall (time-resolved spectra)
    wl_pl = np.linspace(700, 840, 141)
    wf = {"Wavelength (nm)": wl_pl}
    for t_s in (0, 30, 60, 90, 120):
        center = 772.0 + 0.06 * t_s
        wf[f"{t_s} s"] = (1.0 - 0.002 * t_s) * np.exp(-0.5 * ((wl_pl - center) / 14.0) ** 2)
    pd.DataFrame(wf).to_csv(d / "waterfall_pl.csv", index=False)

    # 6. Stability (line_marker)
    t_h = np.array([0, 50, 100, 200, 300, 400, 500, 600, 800, 1000], dtype=float)
    pce_ctrl = 1.0 * np.exp(-t_h / 1200.0) + rng.normal(0, 0.008, size=len(t_h))
    pce_mod = 1.0 * np.exp(-t_h / 4500.0) + rng.normal(0, 0.006, size=len(t_h))
    pce_ctrl[0], pce_mod[0] = 1.0, 1.0
    pd.DataFrame({"Time (h)": t_h, "Control": np.clip(pce_ctrl, 0, 1.02),
                  "Target": np.clip(pce_mod, 0, 1.02)}).to_csv(d / "stability.csv", index=False)


def run_cmd(args: list[str]):
    res = subprocess.run([PY, str(HERE / "make_template.py"), *args], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(args)}")
    print(res.stdout.strip())


def check_tiff(path: Path, expected_mm: float = 89.0):
    with Image.open(path) as im:
        assert im.mode == "RGB", f"{path}: mode={im.mode}"
        assert im.info.get("compression") == "tiff_lzw", f"{path}: compression={im.info.get('compression')}"
        dpi = im.info.get("dpi", (0, 0))
        assert min(dpi) >= 600, f"{path}: dpi={dpi}"
        w_mm = im.size[0] / dpi[0] * 25.4
        assert abs(w_mm - expected_mm) <= 0.1, f"{path}: width={w_mm:.2f} mm != {expected_mm}"
        assert im.info.get("icc_profile"), f"{path}: missing ICC profile"
    ev = json.loads(path.with_suffix(".evidence.json").read_text(encoding="utf-8"))
    assert ev["font"]["family"] == "Arial" and ev["font"]["is_arial_bold"]
    if ev.get("kind") != "3d":
        sys.path.insert(0, str(HERE))
        import verify_core as vc
        fs = vc.font_and_strokes(ev, path.stem)
        assert not fs["problems"], f"{path.name} QA problems: {fs['problems']}"


def main():
    data_dir = HERE / "demo" / "template_data"
    out_dir = HERE / "demo_out" / "templates"
    make_synthetic_inputs(data_dir)

    cases = [
        (["--preset", "jv", "--input", str(data_dir / "jv.csv"),
          "--out", str(out_dir / "t01_jv.tiff"), "--palette", "nature-4c-1"], 89.0),
        (["--preset", "light_intensity", "--input", str(data_dir / "light_intensity.csv"),
          "--out", str(out_dir / "t02_light_intensity.tiff")], 89.0),
        (["--preset", "eqe_jsc", "--input", str(data_dir / "eqe_jsc.csv"),
          "--out", str(out_dir / "t03_eqe_jsc.tiff")], 89.0),
        (["--template", "mapping_2d", "--input", str(data_dir / "map_xyz.csv"),
          "--out", str(out_dir / "t04_mapping_2d.tiff")], 89.0),
        (["--template", "mapping_3d", "--style3d", "surface", "--input", str(data_dir / "map_xyz.csv"),
          "--out", str(out_dir / "t05_mapping_3d_surface.tiff")], 89.0),
        (["--template", "mapping_3d", "--style3d", "waterfall", "--input", str(data_dir / "waterfall_pl.csv"),
          "--out", str(out_dir / "t06_mapping_3d_waterfall.tiff"), "--ylabel", "Time (s)"], 89.0),
        (["--preset", "stability", "--input", str(data_dir / "stability.csv"),
          "--out", str(out_dir / "t07_stability.tiff"), "--palette", "nature-4c-1",
          "--ylim", "0.3,1.08"], 89.0),
    ]
    for args, w_mm in cases:
        run_cmd(args)
        tif = Path(args[args.index("--out") + 1])
        check_tiff(tif, w_mm)

    print(f"ALL {len(cases)} TEMPLATE TESTS PASSED")


if __name__ == "__main__":
    main()
