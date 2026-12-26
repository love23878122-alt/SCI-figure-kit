"""Token-efficient, reusable Nature-style figure templates for PSC & Perovskite PD research.

Supports four fixed templates (plus built-in PSC/PD presets) with full Nature
style compliance (89/183 mm, >=600 dpi RGB LZW TIFF, sRGB ICC, Arial Bold
12/10 pt, 1.5/1.25/1.0 pt strokes):

  1. xy_plot     -- pure line, pure scatter, line+marker, or errorbar
                    Presets: jv, iv_dark_light, it_on_off, light_intensity, stability
  2. dual_y      -- left + right y-axis curves with matched spine/tick/label colours
                    Presets: eqe_jsc, pd_resp_dstar, uvvis_pl
  3. mapping_2d  -- 2D spatial/spectral heatmap (auto-detects matrix or x,y,z table)
  4. mapping_3d  -- 3D surface or 3D waterfall plot (matrix or x,y,z table)

Usage (single CLI call, zero code editing):
    python make_template.py --template xy_plot --preset jv --input jv.csv --out out/jv.tiff
    python make_template.py --template dual_y --preset eqe_jsc --input eqe.csv --out out/eqe.tiff
    python make_template.py --template mapping_2d --input map.csv --out out/map2d.tiff --cbar-label "PLQY (%)"
    python make_template.py --template mapping_3d --style3d waterfall --input spectra.csv --out out/map3d.tiff
    python make_template.py --spec figures_spec.json --out out_dir
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import palettes  # noqa: E402
import paper_style as ps  # noqa: E402
import sample_colors as sc  # noqa: E402

DEFAULT_SPEC_COLORS = ("#2166AC", "#B35806", "#1B7837", "#762A83", "#D95F02", "#4D4D4D")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

# Built-in PSC / Perovskite PD presets so callers do not repeat boilerplate labels/scales.
PRESETS = {
    "jv": {
        "template": "xy_plot",
        "mode": "line",
        "xlabel": "Voltage (V)",
        "ylabel": "Current density (mA cm$^{-2}$)",
        "hline": 0.0,
        "vline": 0.0,
    },
    "iv_dark_light": {
        "template": "xy_plot",
        "mode": "line",
        "xlabel": "Voltage (V)",
        "ylabel": "|Current density| (mA cm$^{-2}$)",
        "yscale": "log",
    },
    "it_on_off": {
        "template": "xy_plot",
        "mode": "line",
        "xlabel": "Time (s)",
        "ylabel": "Current density (mA cm$^{-2}$)",
    },
    "light_intensity": {
        "template": "xy_plot",
        "mode": "scatter",
        "xlabel": "Light intensity (mW cm$^{-2}$)",
        "ylabel": "Photocurrent (mA cm$^{-2}$)",
        "xscale": "log",
        "yscale": "log",
    },
    "stability": {
        "template": "xy_plot",
        "mode": "line_marker",
        "xlabel": "Time (h)",
        "ylabel": "Normalized PCE",
    },
    "eqe_jsc": {
        "template": "dual_y",
        "xlabel": "Wavelength (nm)",
        "ylabel": "EQE (%)",
        "y2label": "Integrated $J_{\\mathrm{sc}}$ (mA cm$^{-2}$)",
    },
    "pd_resp_dstar": {
        "template": "dual_y",
        "xlabel": "Wavelength (nm)",
        "ylabel": "Responsivity (A W$^{-1}$)",
        "y2label": "Specific detectivity (Jones)",
        "y2scale": "log",
    },
    "uvvis_pl": {
        "template": "dual_y",
        "xlabel": "Wavelength (nm)",
        "ylabel": "Absorbance (a.u.)",
        "y2label": "PL intensity (a.u.)",
    },
}


# --------------------------------------------------------------------- I/O helpers

def _normalize_text(s: str | None) -> str | None:
    """Convert Unicode superscripts/minus like cm⁻¹ into mathtext cm$^{-1}$ if needed."""
    if s is None:
        return None
    s = s.replace("\u2212", "-")
    s = re.sub(r"([A-Za-z0-9)])([\u2070-\u2079\u00b9\u00b2\u00b3\u207b\u207a]+)",
               lambda m: f"{m.group(1)}$^{{{m.group(2).translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+'))}}}$",
               s)
    return s


def load_table(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    """Load .csv, .txt (tab/whitespace/comma/semicolon), or .xlsx/.xls into a DataFrame."""
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    if ext == ".csv":
        return pd.read_csv(path)
    # .txt or other delimited text: try comma, tab, semicolon, whitespace
    text = path.read_text(encoding="utf-8", errors="replace")
    first = next((ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
    if "\t" in first:
        return pd.read_csv(path, sep="\t", comment="#", index_col=False)
    if "," in first:
        return pd.read_csv(path, sep=",", comment="#", index_col=False)
    if ";" in first:
        return pd.read_csv(path, sep=";", comment="#", index_col=False)
    return pd.read_csv(path, sep=r"\s+", comment="#")


def _parse_float_pair(val) -> tuple[float, float] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]), float(val[1])
    parts = [float(p.strip()) for p in str(val).split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated numbers, got {val!r}")
    return parts[0], parts[1]


def _resolve_cols(df: pd.DataFrame, spec, default_indices: list[int]) -> list[str]:
    if spec is None:
        return [str(df.columns[i]) for i in default_indices if i < len(df.columns)]
    items = spec if isinstance(spec, (list, tuple)) else [s.strip() for s in str(spec).split(",") if s.strip()]
    out = []
    cols = [str(c) for c in df.columns]
    for item in items:
        if item in cols:
            out.append(item)
        elif item.isdigit() and int(item) < len(cols):
            out.append(cols[int(item)])
        else:
            raise KeyError(f"Column {item!r} not found in {cols}")
    return out


def _resolve_series_styles(names: list[str], palette_name: str | None,
                           sample_map: dict | None, spec_colors=DEFAULT_SPEC_COLORS,
                           spec_linestyles=None):
    """Assign colours and linestyles respecting palettes.py and sample_colors.py."""
    n = len(names)
    styles = list(spec_linestyles) if spec_linestyles else ["-"] * n
    if sample_map is not None:
        res = sc.resolve_colors(names, palette_name, sample_map)
        colors = [res["table"][sc.clean_name(k)]["color"] or spec_colors[i % len(spec_colors)]
                  for i, k in enumerate(names)]
        styles = [palettes.MPL_LINESTYLE[res["table"][sc.clean_name(k)]["linestyle"]]
                  if res["table"][sc.clean_name(k)]["linestyle"] else styles[i]
                  for i, k in enumerate(names)]
        return colors, styles
    if palette_name:
        a = palettes.assign_series(n, palette_name, linestyles=spec_linestyles)
        if a["warning"]:
            print(f"WARNING: {a['warning']}", flush=True)
        return a["colors"], a["mpl_linestyles"]
    return [spec_colors[i % len(spec_colors)] for i in range(n)], styles


def _load_grid_data(path: Path, fmt: str = "auto", sheet: str | int = 0):
    """Load 2D/3D grid data from either a matrix or an (x, y, z) 3-column table.

    Returns (x_1d, y_1d, Z_2d, detected_format, col_labels).
    Z_2d has shape (len(y_1d), len(x_1d)).
    """
    df = load_table(path, sheet=sheet)
    df = df.dropna(how="all").dropna(axis=1, how="all")

    if fmt == "auto":
        if df.shape[1] == 3 and df.shape[0] > 9:
            # Heuristic: 3-column table with repeated x or y values is (x, y, z)
            ux = df.iloc[:, 0].nunique()
            uy = df.iloc[:, 1].nunique()
            if ux < df.shape[0] and uy < df.shape[0] and ux * uy >= df.shape[0] * 0.8:
                fmt = "xyz"
            else:
                fmt = "matrix"
        else:
            fmt = "matrix"

    if fmt == "xyz":
        x_raw = df.iloc[:, 0].to_numpy(dtype=float)
        y_raw = df.iloc[:, 1].to_numpy(dtype=float)
        z_raw = df.iloc[:, 2].to_numpy(dtype=float)
        xs = np.sort(np.unique(x_raw))
        ys = np.sort(np.unique(y_raw))
        piv = df.pivot_table(index=df.columns[1], columns=df.columns[0], values=df.columns[2], aggfunc="mean")
        piv = piv.reindex(index=ys, columns=xs)
        Z = piv.to_numpy(dtype=float)
        return xs, ys, Z, "xyz", (str(df.columns[0]), str(df.columns[1]), str(df.columns[2]))

    # Matrix format: check if first column is non-monotonic/coordinate or if all numeric
    # Try parsing column headers as numeric x coordinates; if not, use 0..N-1.
    first_col_vals = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    rest_numeric = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    col_headers_num = pd.to_numeric(pd.Index(df.columns[1:]), errors="coerce")

    if first_col_vals.notna().all() and not rest_numeric.isna().any().any():
        # Check if first column header looks like a label (non-numeric) or col headers are numeric
        first_hdr_num = pd.to_numeric(pd.Series([df.columns[0]]), errors="coerce").notna().iloc[0]
        if (not first_hdr_num) or col_headers_num.notna().all():
            ys = first_col_vals.to_numpy(dtype=float)
            xs = (col_headers_num.to_numpy(dtype=float) if col_headers_num.notna().all()
                  else np.arange(df.shape[1] - 1, dtype=float))
            Z = rest_numeric.to_numpy(dtype=float)
            return xs, ys, Z, "matrix", (str(df.columns[0]), "Y", "Value")

    # Pure numeric matrix (no coordinate column)
    Z = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    xs = np.arange(Z.shape[1], dtype=float)
    ys = np.arange(Z.shape[0], dtype=float)
    return xs, ys, Z, "matrix_raw", ("X", "Y", "Value")


# --------------------------------------------------------------------- layout / QA helpers

def _fit_dual_y_layout(fig, ax, ax2, clearance_mm: float):
    """Fit data box for twin-y axes so both left & right labels stay inside clearance."""
    W, H = fig.canvas.get_width_height()
    target = clearance_mm / 25.4 * fig.dpi
    L, B, R, T = 0.20 * W, 0.18 * H, 0.20 * W, 0.05 * H
    for _ in range(10):
        Li, Bi = round(L), round(B)
        width, height = W - Li - round(R), H - Bi - round(T)
        rect = [Li / W, Bi / H, max(10, width) / W, max(10, height) / H]
        ax.set_position(rect)
        ax2.set_position(rect)
        rgb = ps.render_rgb(fig)
        gaps = ps.edge_clearance_px(rgb)
        d = {k: target - v for k, v in gaps.items()}
        L += d["left"]
        B += d["bottom"]
        R += d["right"]
        T += d["top"]
        if max(abs(v) for v in d.values()) <= 1:
            break
    # Grow height if vertical labels exceed data box
    need = ps.vertical_label_excess_px(fig, ax, None)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb2 = ax2.get_window_extent(r)
    lab2_len = ax2.yaxis.label.get_window_extent(r).height if ax2.yaxis.label.get_text() else 0.0
    slack = ps.LABEL_BOX_SLACK_MM / 25.4 * fig.dpi
    need = max(need, max(0.0, lab2_len + slack - bb2.height))
    if need > 0:
        step = ps.HEIGHT_STEP_MM / 25.4 * fig.dpi
        add = math.ceil(need / step) * step
        new_h = round(H + add)
        fig.set_size_inches(W / fig.dpi, new_h / fig.dpi)
        w_mm, h_mm = getattr(fig, "_paper_target_mm", (W / fig.dpi * 25.4, H / fig.dpi * 25.4))
        fig._paper_target_mm = (w_mm, round(h_mm + add / fig.dpi * 25.4, 1))
        return _fit_dual_y_layout(fig, ax, ax2, clearance_mm)

    ps.close_spine_corners(ax)
    ps.close_spine_corners(ax2)
    rgb = ps.render_rgb(fig)
    gaps = ps.edge_clearance_px(rgb)
    return {"clearance_px": gaps,
            "clearance_mm": {k: v / fig.dpi * 25.4 for k, v in gaps.items()}}


def _place_dual_y_legend(ax, ax2):
    """Place legend on dual-y plot avoiding lines on both axes."""
    legend = ax.get_legend()
    if legend is None:
        return None
    fig = ax.figure
    best = None
    for loc in ps.LEGEND_LOCATIONS:
        legend.set_loc(loc)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        lb = legend.get_window_extent(r)
        hits = ps.legend_data_hits(ax, legend, r)
        box = ax2.get_window_extent(r)
        if lb.x0 < box.x0 or lb.x1 > box.x1 or lb.y0 < box.y0 or lb.y1 > box.y1:
            hits += 10 ** 6
        for line in ax2.lines:
            xy = np.column_stack(line.get_data()).astype(float)
            pts = line.get_transform().transform(xy)
            if len(pts) > 1:
                t = np.linspace(0, len(pts) - 1, max(4000, len(pts)))
                i = np.minimum(t.astype(int), len(pts) - 2)
                f = (t - i)[:, None]
                pts = pts[i] * (1 - f) + pts[i + 1] * f
            hits += int(((pts[:, 0] >= lb.x0) & (pts[:, 0] <= lb.x1) &
                         (pts[:, 1] >= lb.y0) & (pts[:, 1] <= lb.y1)).sum())
        if best is None or hits < best[0]:
            best = (hits, loc)
        if hits == 0:
            break
    legend.set_loc(best[1])
    if best[0] > 0:
        legend.set_frame_on(True)
        frame = legend.get_frame()
        frame.set_facecolor("white")
        frame.set_alpha(0.92)
        frame.set_edgecolor("none")
    return {"loc": best[1], "hits": best[0]}


def _finalize_2d(fig, ax, cax, out_tiff: Path, font: ps.FontInfo, kind: str,
                 clearance_mm: float, meta: dict, fixed_dpi: int | None = None):
    """Fit layout, thin ticks, place legend clear of data, export TIFF + QA records."""
    if len(fig.axes) == 2 and cax is None and fig.axes[1].get_yaxis().get_label_position() == "right":
        # dual_y
        ax2 = fig.axes[1]
        layout = _fit_dual_y_layout(fig, ax, ax2, clearance_mm)
        ps.thin_ticks(ax)
        ps.thin_ticks(ax2)
        if ax.get_legend() is not None:
            legend_info = _place_dual_y_legend(ax, ax2)
            layout["legend"] = legend_info
    else:
        layout = ps.fit_layout(fig, ax, cax=cax, clearance_mm=clearance_mm)
        thinned = ps.thin_ticks(ax)
        if thinned:
            layout = ps.fit_layout(fig, ax, cax=cax, clearance_mm=clearance_mm)
            layout["tick_thinning"] = thinned
        if ax.get_legend() is not None:
            legend_info = ps.place_legend_clear(ax)
            if legend_info and "headroom_fraction" in legend_info:
                loc = legend_info["loc"]
                layout = ps.fit_layout(fig, ax, cax=cax, clearance_mm=clearance_mm)
                ax.get_legend().set_loc(loc)
                ps.close_spine_corners(ax)
            layout["legend"] = legend_info

    out_tiff.parent.mkdir(parents=True, exist_ok=True)
    ps.export_tiff(fig, out_tiff)
    record = ps.describe_figure(fig, font, kind)
    w_mm, h_mm = (round(v * 25.4, 2) for v in record["canvas_in"])
    record.update({"figure": out_tiff.stem, "tiff": out_tiff.name, "layout": layout,
                   "canvas_mm": [w_mm, h_mm],
                   "target_mm": list(fig._paper_target_mm), "template_meta": meta})
    qa_dir = out_tiff.parent / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / f"{out_tiff.stem}.style.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    # Also write sidecar .evidence.json for make_composite.py imported artwork verification
    out_tiff.with_suffix(".evidence.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    plt.close(fig)
    print(f"SAVED {out_tiff} ({w_mm}x{h_mm} mm @ {record['dpi']:g} dpi)")
    return record


# --------------------------------------------------------------------- templates

def _parse_str_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, (list, tuple)):
        return [str(v).strip() for v in val if str(v).strip()]
    return [s.strip() for s in str(val).split(",") if s.strip()]


def _apply_custom_colors_and_labels(names: list[str], colors: list[str], cfg: dict) -> tuple[list[str], list[str]]:
    custom_colors = _parse_str_list(cfg.get("colors"))
    if custom_colors:
        colors = [custom_colors[i % len(custom_colors)] for i in range(len(names))]
    custom_labels = _parse_str_list(cfg.get("legend_labels"))
    labels = [custom_labels[i] if i < len(custom_labels) else names[i] for i in range(len(names))]
    return labels, colors


def render_xy_plot(cfg: dict, out_tiff: Path, font: ps.FontInfo,
                   width_mm: float, dpi: int, clearance_mm: float,
                   palette_name: str | None, sample_map: dict | None):
    df = load_table(Path(cfg["input"]), sheet=cfg.get("sheet", 0))
    xcol = _resolve_cols(df, cfg.get("xcol"), [0])[0]
    ycols = _resolve_cols(df, cfg.get("ycols"), list(range(1, len(df.columns))))
    mode = cfg.get("mode", "line")
    yerr_cols = _resolve_cols(df, cfg.get("yerr_cols"), []) if cfg.get("yerr_cols") else []

    x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(dtype=float)
    custom_labels = _parse_str_list(cfg.get("legend_labels"))
    labels = [custom_labels[i] if i < len(custom_labels) else ycols[i] for i in range(len(ycols))]
    colors, styles = _resolve_series_styles(labels, palette_name, sample_map)
    labels, colors = _apply_custom_colors_and_labels(labels, colors, cfg)

    fig, ax = ps.new_figure(dpi, width_mm, cfg.get("height_mm"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))

    msize = float(cfg.get("marker_size", 4.5))
    mstyle = cfg.get("marker_style", "auto")
    mev = int(cfg["markevery"]) if cfg.get("markevery") else None
    for i, yc in enumerate(ycols):
        y = pd.to_numeric(df[yc], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        xi, yi = x[mask], y[mask]
        mk = "o" if mstyle in ("circle", "sphere") else MARKERS[i % len(MARKERS)]
        mec = "white" if mstyle in ("circle", "sphere") else colors[i]
        mew = 0.65 if mstyle in ("circle", "sphere") else 0.8
        ms_eff = max(msize, 5.2) if mstyle == "sphere" else msize
        lab = labels[i]
        if mode == "scatter":
            ax.plot(xi, yi, label=lab, color=colors[i], linestyle="none",
                    marker=mk, markersize=ms_eff, markeredgecolor=mec, markeredgewidth=mew, markevery=mev)
        elif mode == "line_marker":
            ax.plot(xi, yi, label=lab, color=colors[i], linestyle=styles[i],
                    linewidth=ps.DATA_LINE_PT, marker=mk, markersize=ms_eff,
                    markeredgecolor=mec, markeredgewidth=mew, markevery=mev)
        elif mode == "errorbar" and i < len(yerr_cols):
            ye = pd.to_numeric(df[yerr_cols[i]], errors="coerce").to_numpy(dtype=float)[mask]
            ax.errorbar(xi, yi, yerr=ye, label=lab, color=colors[i], linestyle=styles[i],
                        linewidth=ps.DATA_LINE_PT, marker=mk, markersize=ms_eff,
                        markeredgecolor=mec, markeredgewidth=mew, capsize=2.5, elinewidth=1.0)
        else:
            ax.plot(xi, yi, label=lab, color=colors[i], linestyle=styles[i], linewidth=ps.DATA_LINE_PT)
        if mstyle == "sphere" and mode in ("scatter", "line_marker", "errorbar"):
            from matplotlib.transforms import ScaledTranslation
            trans = ax.transData + ScaledTranslation(-0.9 / 72.0, 0.9 / 72.0, fig.dpi_scale_trans)
            ax.plot(xi, yi, label="_nolegend_", linestyle="none", marker="o",
                    markersize=max(1.4, ms_eff * 0.30), markerfacecolor="#FFFFFF",
                    markeredgecolor="none", alpha=0.85, markevery=mev, transform=trans, zorder=4)

    if cfg.get("hline") is not None:
        ax.axhline(float(cfg["hline"]), color="#888888", linestyle="--", linewidth=ps.DATA_LINE_PT, zorder=0)
    if cfg.get("vline") is not None:
        ax.axvline(float(cfg["vline"]), color="#888888", linestyle="--", linewidth=ps.DATA_LINE_PT, zorder=0)

    if cfg.get("xscale") == "log":
        ax.set_xscale("log")
    if cfg.get("yscale") == "log":
        ax.set_yscale("log")
    if mode in ("scatter", "line_marker", "errorbar"):
        if not cfg.get("xlim"):
            ax.margins(x=0.06)
        if not cfg.get("ylim"):
            ax.margins(y=0.08)
    if xlim := _parse_float_pair(cfg.get("xlim")):
        ax.set_xlim(*xlim)
    if ylim := _parse_float_pair(cfg.get("ylim")):
        ax.set_ylim(*ylim)
    if cfg.get("invert_x"):
        ax.invert_xaxis()
    if cfg.get("invert_y"):
        ax.invert_yaxis()

    ax.set_xlabel(_normalize_text(cfg.get("xlabel") or xcol))
    ax.set_ylabel(_normalize_text(cfg.get("ylabel") or (ycols[0] if len(ycols) == 1 else "Value")))
    if len(ycols) > 1 or cfg.get("show_legend"):
        ax.legend(frameon=False, fontsize=ps.TICK_PT)

    return _finalize_2d(fig, ax, None, out_tiff, font, "spectrum", clearance_mm,
                        {"template": "xy_plot", "mode": mode, "preset": cfg.get("preset"),
                         "input": str(cfg["input"]), "xcol": xcol, "ycols": ycols})


def render_dual_y(cfg: dict, out_tiff: Path, font: ps.FontInfo,
                  width_mm: float, dpi: int, clearance_mm: float,
                  palette_name: str | None, sample_map: dict | None):
    df = load_table(Path(cfg["input"]), sheet=cfg.get("sheet", 0))
    xcol = _resolve_cols(df, cfg.get("xcol"), [0])[0]
    if cfg.get("ycols") and cfg.get("y2cols"):
        ycols = _resolve_cols(df, cfg["ycols"], [])
        y2cols = _resolve_cols(df, cfg["y2cols"], [])
    elif len(df.columns) >= 3:
        ycols = [str(df.columns[1])]
        y2cols = [str(df.columns[2])]
    else:
        raise ValueError("dual_y requires at least 3 columns (x, y_left, y_right)")

    x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(dtype=float)
    all_names = ycols + y2cols
    custom_labels = _parse_str_list(cfg.get("legend_labels"))
    all_labels = [custom_labels[i] if i < len(custom_labels) else all_names[i] for i in range(len(all_names))]
    colors, styles = _resolve_series_styles(all_labels, palette_name, sample_map,
                                            spec_colors=("#2166AC", "#B35806", "#1B7837", "#762A83"),
                                            spec_linestyles=["-"] * len(ycols) + ["--"] * len(y2cols))
    labels, colors = _apply_custom_colors_and_labels(all_labels, colors, cfg)

    fig, ax = ps.new_figure(dpi, width_mm, cfg.get("height_mm"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))

    ax2 = ax.twinx()
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))
    # Keep top ticks off; show right spine & right ticks on ax2
    for side, sp in ax2.spines.items():
        sp.set_visible(side == "right")
        sp.set_linewidth(ps.SPINE_PT)
        sp.set_position(("outward", ps.SPINE_PT / 2))
        sp.set_capstyle("projecting")
    ax2.tick_params(axis="y", which="both", left=False, labelleft=False,
                    right=True, labelright=True, width=ps.TICK_WIDTH_PT, labelsize=ps.TICK_PT)
    ax2.set_title("")

    lines = []
    for i, yc in enumerate(ycols):
        y = pd.to_numeric(df[yc], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        ln, = ax.plot(x[mask], y[mask], label=labels[i], color=colors[i], linestyle=styles[i], linewidth=ps.DATA_LINE_PT)
        lines.append(ln)

    for j, y2c in enumerate(y2cols):
        idx = len(ycols) + j
        y2 = pd.to_numeric(df[y2c], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y2)
        ln, = ax2.plot(x[mask], y2[mask], label=labels[idx], color=colors[idx], linestyle=styles[idx], linewidth=ps.DATA_LINE_PT)
        lines.append(ln)

    if cfg.get("xscale") == "log":
        ax.set_xscale("log")
    if cfg.get("yscale") == "log":
        ax.set_yscale("log")
    if cfg.get("y2scale") == "log":
        ax2.set_yscale("log")
    if xlim := _parse_float_pair(cfg.get("xlim")):
        ax.set_xlim(*xlim)
    if ylim := _parse_float_pair(cfg.get("ylim")):
        ax.set_ylim(*ylim)
    if y2lim := _parse_float_pair(cfg.get("y2lim")):
        ax2.set_ylim(*y2lim)

    c_left = colors[0] if len(ycols) == 1 else "black"
    c_right = colors[len(ycols)] if len(y2cols) == 1 else "black"
    ax.set_xlabel(_normalize_text(cfg.get("xlabel") or xcol))
    ax.set_ylabel(_normalize_text(cfg.get("ylabel") or ycols[0]), color=c_left,
                  fontsize=ps.AXIS_LABEL_PT, fontweight="bold")
    ax2.set_ylabel(_normalize_text(cfg.get("y2label") or y2cols[0]), color=c_right,
                   fontsize=ps.AXIS_LABEL_PT, fontweight="bold")
    ax.tick_params(axis="y", colors=c_left)
    ax2.tick_params(axis="y", colors=c_right)
    ax.spines["left"].set_color(c_left)
    ax2.spines["right"].set_color(c_right)

    if len(lines) > 1 or cfg.get("show_legend"):
        ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=ps.TICK_PT)

    return _finalize_2d(fig, ax, None, out_tiff, font, "dual_y", clearance_mm,
                        {"template": "dual_y", "preset": cfg.get("preset"),
                         "input": str(cfg["input"]), "xcol": xcol, "ycols": ycols, "y2cols": y2cols})


def render_mapping_2d(cfg: dict, out_tiff: Path, font: ps.FontInfo,
                      width_mm: float, dpi: int, clearance_mm: float):
    xs, ys, Z, det_fmt, cols = _load_grid_data(Path(cfg["input"]),
                                               fmt=cfg.get("format", "auto"),
                                               sheet=cfg.get("sheet", 0))
    # Auto-raise DPI so every native cell is >= 2 device px wide/tall
    min_box_mm = width_mm * 0.6
    req_dpi = max(dpi, math.ceil(max(Z.shape) * 2 / (min_box_mm / 25.4)))
    fig, ax = ps.new_figure(req_dpi, width_mm, cfg.get("height_mm"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))

    cmap = cfg.get("cmap", "viridis")
    clim = _parse_float_pair(cfg.get("clim"))
    vmin, vmax = clim if clim else (float(np.nanmin(Z)), float(np.nanmax(Z)))
    mesh = ax.pcolormesh(xs, ys, Z, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest", rasterized=True)
    if cfg.get("origin") == "upper" or (cfg.get("origin") is None and det_fmt == "matrix_raw"):
        ax.invert_yaxis()
    ax.set_xlim(float(xs.min()), float(xs.max()))
    ax.set_ylim(float(ys.max()) if ax.yaxis_inverted() else float(ys.min()),
                float(ys.min()) if ax.yaxis_inverted() else float(ys.max()))

    ax.set_xlabel(_normalize_text(cfg.get("xlabel") or (cols[0] if det_fmt == "xyz" else "X")))
    ax.set_ylabel(_normalize_text(cfg.get("ylabel") or (cols[1] if det_fmt == "xyz" else "Y")))
    cbar_label = _normalize_text(cfg.get("cbar_label") or (cols[2] if det_fmt == "xyz" else "Intensity (a.u.)"))
    cb = ps.add_colorbar(fig, ax, mesh, cbar_label, location="right")
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))

    return _finalize_2d(fig, ax, cb.ax, out_tiff, font, "map", clearance_mm,
                        {"template": "mapping_2d", "detected_format": det_fmt,
                         "shape": list(Z.shape), "cmap": cmap, "clim": [vmin, vmax],
                         "input": str(cfg["input"])})


def render_mapping_3d(cfg: dict, out_tiff: Path, font: ps.FontInfo,
                      width_mm: float, dpi: int, clearance_mm: float,
                      palette_name: str | None):
    style3d = cfg.get("style3d", "surface")
    view = _parse_float_pair(cfg.get("view")) or ((28.0, -55.0) if style3d == "surface" else (22.0, -60.0))
    height_mm = cfg.get("height_mm") or (width_mm * 0.82 if width_mm < 120 else width_mm * 0.65)

    fig = plt.figure(figsize=(ps.mm_to_in(width_mm), ps.mm_to_in(height_mm)), dpi=dpi, facecolor="white")
    fig._paper_target_mm = (width_mm, height_mm)
    ax = fig.add_subplot(111, projection="3d", facecolor="white")
    ax.view_init(elev=view[0], azim=view[1])

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#CCCCCC")
        axis.pane.set_linewidth(0.8)
        axis._axinfo["grid"]["color"] = "#E5E5E5"
        axis._axinfo["grid"]["linewidth"] = 0.5
        axis.label.set_fontsize(ps.AXIS_LABEL_PT)
        axis.label.set_fontweight("bold")
        axis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 5, 10]))
    ax.tick_params(which="both", labelsize=ps.TICK_PT, width=ps.TICK_WIDTH_PT)

    if style3d == "waterfall":
        df = load_table(Path(cfg["input"]), sheet=cfg.get("sheet", 0))
        xcol = _resolve_cols(df, cfg.get("xcol"), [0])[0]
        ycols = _resolve_cols(df, cfg.get("ycols"), list(range(1, len(df.columns))))
        x = pd.to_numeric(df[xcol], errors="coerce").to_numpy(dtype=float)
        # Try parsing ycol names as numeric z/y-slice positions; else 0..N-1
        z_pos = []
        for idx, yc in enumerate(ycols):
            try:
                z_pos.append(float(re.findall(r"[-+]?\d*\.?\d+", yc)[0]))
            except Exception:
                z_pos.append(float(idx))
        if len(set(z_pos)) != len(z_pos):
            z_pos = [float(i) for i in range(len(ycols))]

        cmap = plt.get_cmap(cfg.get("cmap", "viridis"))
        if palette_name:
            colors = palettes.assign_series(len(ycols), palette_name)["colors"]
        else:
            colors = [cmap(i / max(1, len(ycols) - 1)) for i in range(len(ycols))]

        for i, yc in enumerate(ycols):
            val = pd.to_numeric(df[yc], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(val)
            ax.plot(x[mask], np.full(mask.sum(), z_pos[i]), val[mask],
                    color=colors[i], linestyle="-", linewidth=ps.DATA_LINE_PT)

        ax.set_xlabel(_normalize_text(cfg.get("xlabel") or xcol), labelpad=5)
        ax.set_ylabel(_normalize_text(cfg.get("ylabel") or "Slice"), labelpad=5)
        ax.set_zlabel(_normalize_text(cfg.get("zlabel") or "Intensity (a.u.)"), labelpad=5)
        fig.subplots_adjust(left=0.04, right=0.88, bottom=0.15, top=0.95)
        meta = {"template": "mapping_3d", "style3d": "waterfall", "n_slices": len(ycols),
                "input": str(cfg["input"])}
    else:
        xs, ys, Z, det_fmt, cols = _load_grid_data(Path(cfg["input"]),
                                                   fmt=cfg.get("format", "auto"),
                                                   sheet=cfg.get("sheet", 0))
        X, Y = np.meshgrid(xs, ys)
        cmap = cfg.get("cmap", "viridis")
        clim = _parse_float_pair(cfg.get("clim"))
        vmin, vmax = clim if clim else (float(np.nanmin(Z)), float(np.nanmax(Z)))
        surf = ax.plot_surface(X, Y, Z, cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax),
                               edgecolor="none", antialiased=True, rcount=min(200, Z.shape[0]),
                               ccount=min(200, Z.shape[1]))
        cb = fig.colorbar(surf, ax=ax, shrink=0.56, pad=0.26, aspect=16)
        cb.outline.set_linewidth(ps.SPINE_PT)
        cb.ax.tick_params(which="both", width=ps.TICK_WIDTH_PT, labelsize=ps.TICK_PT)
        cb.set_label(_normalize_text(cfg.get("cbar_label") or cfg.get("zlabel") or cols[2]),
                     fontsize=ps.AXIS_LABEL_PT, fontweight="bold", labelpad=ps.COLORBAR_LABELPAD_PT)
        ax.set_xlabel(_normalize_text(cfg.get("xlabel") or cols[0]), labelpad=5)
        ax.set_ylabel(_normalize_text(cfg.get("ylabel") or cols[1]), labelpad=5)
        ax.set_zlabel(_normalize_text(cfg.get("zlabel") or cols[2]), labelpad=4)
        fig.subplots_adjust(left=0.01, right=0.80, bottom=0.14, top=0.95)
        meta = {"template": "mapping_3d", "style3d": "surface", "detected_format": det_fmt,
                "shape": list(Z.shape), "cmap": cmap, "input": str(cfg["input"])}
    out_tiff.parent.mkdir(parents=True, exist_ok=True)
    ps.export_tiff(fig, out_tiff)
    # Record 3D evidence
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    texts = [ps.describe_text(role, t, font, renderer, H, fig.dpi) for role, t in ps._visible_texts(fig)]
    record = {
        "figure": out_tiff.stem, "tiff": out_tiff.name, "kind": "3d",
        "dpi": float(fig.dpi), "canvas_px": [W, H],
        "canvas_mm": [round(W / fig.dpi * 25.4, 3), round(H / fig.dpi * 25.4, 3)],
        "target_mm": list(fig._paper_target_mm),
        "font": font.as_dict(),
        "texts": texts, "titles": [], "template_meta": meta,
    }
    qa_dir = out_tiff.parent / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / f"{out_tiff.stem}.style.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
    out_tiff.with_suffix(".evidence.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    plt.close(fig)
    print(f"SAVED {out_tiff} ({record['canvas_mm'][0]}x{record['canvas_mm'][1]} mm @ {record['dpi']:g} dpi)")
    return record


def render_one(cfg: dict, out_tiff: Path, font: ps.FontInfo,
               width_mm: float, dpi: int, clearance_mm: float,
               palette_name: str | None, sample_map: dict | None):
    if preset_name := cfg.get("preset"):
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset {preset_name!r}; available: {sorted(PRESETS)}")
        merged = {**PRESETS[preset_name], **{k: v for k, v in cfg.items() if v is not None}}
        cfg = merged
    tpl = cfg.get("template")
    if tpl == "xy_plot":
        return render_xy_plot(cfg, out_tiff, font, width_mm, dpi, clearance_mm, palette_name, sample_map)
    if tpl == "dual_y":
        return render_dual_y(cfg, out_tiff, font, width_mm, dpi, clearance_mm, palette_name, sample_map)
    if tpl == "mapping_2d":
        return render_mapping_2d(cfg, out_tiff, font, width_mm, dpi, clearance_mm)
    if tpl == "mapping_3d":
        return render_mapping_3d(cfg, out_tiff, font, width_mm, dpi, clearance_mm, palette_name)
    raise ValueError(f"Unknown template {tpl!r}; expected one of xy_plot, dual_y, mapping_2d, mapping_3d")


def inspect_input(path: Path, sheet: str | int = 0) -> dict:
    """Return compact JSON summary (columns, min/max, grid check, suggested template/preset)."""
    df = load_table(path, sheet=sheet)
    cols = []
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        cols.append({
            "name": str(c),
            "min": round(float(s.min()), 6) if len(s) else None,
            "max": round(float(s.max()), 6) if len(s) else None,
        })
    is_grid = False
    try:
        xs, ys, Z, det_fmt, _ = _load_grid_data(path, fmt="auto", sheet=sheet)
        is_grid = det_fmt == "xyz" or (det_fmt in ("matrix", "matrix_raw") and Z.shape[0] >= 5 and Z.shape[1] >= 5)
    except Exception:
        pass
    joined = " ".join(c["name"].lower() for c in cols)
    if is_grid:
        tpl, preset = "mapping_2d", None
    elif "eqe" in joined and ("jsc" in joined or "current" in joined):
        tpl, preset = "dual_y", "eqe_jsc"
    elif "responsivity" in joined or "detectivity" in joined:
        tpl, preset = "dual_y", "pd_resp_dstar"
    elif "voltage" in joined and ("current" in joined or "j_" in joined):
        tpl, preset = "xy_plot", "jv"
    else:
        tpl, preset = "xy_plot", None
    return {"file": path.name, "rows": int(len(df)), "columns": cols,
            "is_grid": is_grid, "suggested_template": tpl, "suggested_preset": preset}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", action="store_true", help="print compact JSON of columns & min/max and exit")
    ap.add_argument("--template", choices=["xy_plot", "dual_y", "mapping_2d", "mapping_3d"], default=None)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None,
                    help="PSC/PD preset (sets template, mode, default labels/scales)")
    ap.add_argument("--input", type=Path, default=None, help="input .csv / .txt / .xlsx file")
    ap.add_argument("--spec", type=Path, default=None, help="JSON spec file (single dict or list of figure dicts)")
    ap.add_argument("--out", default=None, type=Path, help="output .tiff path (single) or directory (with --spec)")
    ap.add_argument("--double-column", action="store_true", help="183 mm wide (default 89 mm)")
    ap.add_argument("--dpi", type=int, default=600, help="minimum TIFF density (>=600)")
    ap.add_argument("--clearance-mm", type=float, default=ps.DEFAULT_CLEARANCE_MM)
    ap.add_argument("--font", default="Arial")
    ap.add_argument("--font-substitute", default=None)
    ap.add_argument("--palette", default=None, help="palette id from palettes.py (e.g. nature-6c-2)")
    ap.add_argument("--colors", default=None, help="comma-separated hex colors (e.g. '#2166AC,#B35806')")
    ap.add_argument("--legend-labels", default=None, help="comma-separated legend names overriding column headers")
    ap.add_argument("--sample-colors", type=Path, default=None, help="sample_colors.json for same-name-same-colour")
    # Template options
    ap.add_argument("--mode", choices=["line", "scatter", "line_marker", "errorbar"], default=None)
    ap.add_argument("--marker-style", choices=["auto", "circle", "sphere"], default=None)
    ap.add_argument("--markevery", type=int, default=None)
    ap.add_argument("--style3d", choices=["surface", "waterfall"], default=None)
    ap.add_argument("--format", choices=["auto", "matrix", "xyz"], default=None)
    ap.add_argument("--sheet", default=0)
    ap.add_argument("--xcol", default=None)
    ap.add_argument("--ycols", default=None)
    ap.add_argument("--y2cols", default=None)
    ap.add_argument("--yerr-cols", default=None)
    ap.add_argument("--xlabel", default=None)
    ap.add_argument("--ylabel", default=None)
    ap.add_argument("--y2label", default=None)
    ap.add_argument("--zlabel", default=None)
    ap.add_argument("--cbar-label", default=None)
    ap.add_argument("--xscale", choices=["linear", "log"], default=None)
    ap.add_argument("--yscale", choices=["linear", "log"], default=None)
    ap.add_argument("--y2scale", choices=["linear", "log"], default=None)
    ap.add_argument("--xlim", default=None, help="min,max")
    ap.add_argument("--ylim", default=None, help="min,max")
    ap.add_argument("--y2lim", default=None, help="min,max")
    ap.add_argument("--clim", default=None, help="min,max")
    ap.add_argument("--cmap", default=None)
    ap.add_argument("--origin", choices=["lower", "upper"], default=None)
    ap.add_argument("--view", default=None, help="elev,azim for 3D (e.g. 28,-55)")
    ap.add_argument("--hline", type=float, default=None)
    ap.add_argument("--vline", type=float, default=None)
    ap.add_argument("--invert-x", action="store_true")
    ap.add_argument("--invert-y", action="store_true")
    ap.add_argument("--show-legend", action="store_true")
    ap.add_argument("--height-mm", type=float, default=None)
    args = ap.parse_args(argv)

    if args.inspect:
        if not args.input:
            ap.error("--inspect requires --input FILE")
        print(json.dumps(inspect_input(args.input, sheet=args.sheet), ensure_ascii=False))
        return 0
    if not args.out:
        ap.error("--out is required unless --inspect is used")

    if args.palette:
        args.palette = palettes.validate_name(args.palette)
    default_sc = HERE / "figure_configs" / "sample_colors.json"
    sc_path = args.sample_colors or (default_sc if default_sc.exists() else None)
    sample_map = sc.load_map(sc_path) if sc_path else None

    try:
        font = ps.resolve_font(args.font, args.font_substitute)
    except ps.FontError as exc:
        print(f"FONT RESOLUTION FAILED: {exc}", file=sys.stderr)
        return 3
    ps.apply_style(font)
    width_mm = ps.DOUBLE_COLUMN_MM if args.double_column else ps.SINGLE_COLUMN_MM

    if args.spec:
        raw = json.loads(args.spec.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        out_dir = args.out if args.out.suffix.lower() not in (".tif", ".tiff") else args.out.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(items):
            name = item.get("name") or f"template_{idx + 1}"
            out_tiff = out_dir / f"{name}.tiff"
            w = ps.DOUBLE_COLUMN_MM if item.get("double_column", args.double_column) else ps.SINGLE_COLUMN_MM
            render_one(item, out_tiff, font, w, item.get("dpi", args.dpi), args.clearance_mm,
                       item.get("palette", args.palette), sample_map)
        return 0

    if not args.input or (not args.template and not args.preset):
        ap.error("Provide either --spec FILE, or --input FILE with --template / --preset")

    cfg = {k: v for k, v in vars(args).items()
           if v is not None and v is not False and k not in
           ("spec", "out", "double_column", "dpi", "clearance_mm", "font", "font_substitute", "palette", "sample_colors")}
    cfg["input"] = str(args.input)
    out_tiff = args.out if args.out.suffix.lower() in (".tif", ".tiff") else args.out / f"{args.input.stem}.tiff"
    render_one(cfg, out_tiff, font, width_mm, args.dpi, args.clearance_mm, args.palette, sample_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
