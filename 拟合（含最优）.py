# app.py
# -*- coding: utf-8 -*-

import re
import io
import math
import time
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist

import streamlit as st


# ======================
# Models
# ======================
def model_single(t, y0, a, b):
    return y0 + a * (1.0 - np.exp(-b * t))


def model_double(t, y0, a1, b1, a2, b2):
    return y0 + a1 * (1.0 - np.exp(-b1 * t)) + a2 * (1.0 - np.exp(-b2 * t))


def model_weibull(t, y0, a, k, n):
    """Cumulative DH Weibull model: y0 + a*(1-exp(-(k*t)^n)).
    NOTE: t should be non-negative (use relative time within a phase).
    """
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    kt = np.maximum(k * t, 0.0)
    return y0 + a * (1.0 - np.exp(-np.power(kt, n)))


# ======================
# Utils
# ======================
def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(name))


def set_chinese_font():
    plt.rcParams["axes.unicode_minus"] = False
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for f in candidates:
        if f in available:
            plt.rcParams["font.family"] = [f]
            return f
    return None


def r2_rmse(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = np.nan if ss_tot == 0 else 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return r2, rmse, ss_res


def param_ci(popt, pcov, n_obs, alpha=0.05):
    p = len(popt)
    dof = max(int(n_obs - p), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    se = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    lo = popt - tval * se
    hi = popt + tval * se
    return lo, hi, dof


def curve_ci_single(t_grid, popt, pcov, n_obs, alpha=0.05):
    yhat = model_single(t_grid, *popt)
    y0, a, b = popt
    exp_term = np.exp(-b * t_grid)
    J = np.column_stack([
        np.ones_like(t_grid),
        (1.0 - exp_term),
        (a * t_grid * exp_term),
    ])
    var = np.einsum("ij,jk,ik->i", J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi


def curve_ci_double(t_grid, popt, pcov, n_obs, alpha=0.05):
    yhat = model_double(t_grid, *popt)
    y0, a1, b1, a2, b2 = popt
    exp1 = np.exp(-b1 * t_grid)
    exp2 = np.exp(-b2 * t_grid)
    J = np.column_stack([
        np.ones_like(t_grid),
        (1.0 - exp1),
        (a1 * t_grid * exp1),
        (1.0 - exp2),
        (a2 * t_grid * exp2),
    ])
    var = np.einsum("ij,jk,ik->i", J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi


def curve_ci_weibull(t_grid, popt, pcov, n_obs, alpha=0.05):
    """Delta-method CI for Weibull cumulative curve.
    popt = (y0, a, k, n)
    t_grid should be non-negative (relative time).
    """
    yhat = model_weibull(t_grid, *popt)
    y0, a, k, n = popt
    t = np.maximum(np.asarray(t_grid, dtype=float), 0.0)
    kt = np.maximum(k * t, 1e-12)
    z = np.power(kt, n)
    exp_term = np.exp(-z)

    dy0 = np.ones_like(t)
    da = (1.0 - exp_term)

    dz_dk = n * np.power(kt, n - 1.0) * t
    dk = a * exp_term * dz_dk

    dz_dn = z * np.log(kt)
    dn = a * exp_term * dz_dn

    J = np.column_stack([dy0, da, dk, dn])
    var = np.einsum('ij,jk,ik->i', J, pcov, J)
    se = np.sqrt(np.maximum(var, 0.0))
    dof = max(int(n_obs - len(popt)), 1)
    tval = float(t_dist.ppf(1 - alpha / 2, dof))
    lo = yhat - tval * se
    hi = yhat + tval * se
    return yhat, lo, hi


def reorder_fast_slow(popt, pcov):
    # enforce b1>=b2 for interpretability
    y0, a1, b1, a2, b2 = popt
    if b1 >= b2:
        return popt, pcov
    perm = [0, 3, 4, 1, 2]
    return popt[perm], pcov[np.ix_(perm, perm)]


def fig_to_png_bytes(fig, dpi=300):
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    bio.seek(0)
    return bio.getvalue()


def choose_best_model_by_r2(r2_map: dict):
    """
    r2_map: {"single": r2, "double": r2, "weibull": r2} (some may be missing/NaN)
    rule: max R2 wins; ties -> fewer params wins (single < weibull < double)
    """
    k_map = {"single": 3, "weibull": 4, "double": 5}

    candidates = []
    for m, r2 in r2_map.items():
        if r2 is None:
            continue
        if not np.isfinite(r2):
            continue
        candidates.append((m, float(r2)))

    if not candidates:
        return "single", np.nan  # fallback

    candidates.sort(key=lambda x: (-x[1], k_map.get(x[0], 999)))
    best_m, best_r2 = candidates[0]
    return best_m, best_r2


# ======================
# Read CSV: robust wide reading
# ======================
def _make_unique_columns(cols):
    """空表头 -> Unnamed，并把重复列名改成唯一，避免 df[['time', c]] 选到多列报错。"""
    new_cols = []
    seen = {}
    for i, c in enumerate(cols):
        if pd.isna(c) or str(c).strip() == "" or str(c).strip().lower() == "nan":
            c = f"Unnamed: {i}"
        c = str(c).strip()
        if c in seen:
            seen[c] += 1
            c = f"{c}__{seen[c]}"
        else:
            seen[c] = 1
        new_cols.append(c)
    return new_cols


def _find_header_row(df_raw: pd.DataFrame, max_scan=20):
    """在前 max_scan 行中，找第一列含“时间/time”的行作为表头行。"""
    for r in range(min(max_scan, len(df_raw))):
        v = df_raw.iloc[r, 0]
        s = "" if pd.isna(v) else str(v)
        s_low = s.strip().lower()
        if ("时间" in s) or s_low.startswith("time"):
            return r
    return None


def read_wide_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    last_err = None
    for enc in ("utf-8-sig", "gb18030", "gbk", "utf-8"):
        try:
            df_raw = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, header=None)
            df_raw = df_raw.dropna(how="all")

            hdr = _find_header_row(df_raw)
            if hdr is None:
                # 回退：按第二行是表头
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, header=1)
                df.columns = _make_unique_columns(df.columns.tolist())
                df = df.rename(columns={df.columns[0]: "time"})
            else:
                header_vals = _make_unique_columns(df_raw.iloc[hdr].tolist())
                df = df_raw.iloc[hdr + 1:].copy()
                df.columns = header_vals
                df = df.dropna(how="all")
                df = df.rename(columns={df.columns[0]: "time"})

            df["time"] = pd.to_numeric(df["time"], errors="coerce")
            df = df[df["time"].notna()].copy()
            df = df.reset_index(drop=True)
            return df
        except Exception as e:
            last_err = e

    raise RuntimeError(f"CSV读取失败：{last_err}")


def build_protein_groups(columns, n_rep=3):
    cols = list(columns)
    if cols[0] != "time":
        raise ValueError("First column must be 'time'.")

    def is_blank(colname: str) -> bool:
        s = str(colname).strip()
        return (s == "") or s.lower().startswith("unnamed")

    groups = {}
    i = 1
    while i < len(cols):
        name = str(cols[i]).strip()
        if not is_blank(name):
            if i + (n_rep - 1) >= len(cols):
                raise ValueError(f"Protein '{name}' does not have {n_rep} replicate columns.")
            rep_cols = cols[i:i + n_rep]
            groups[name] = rep_cols
            i += n_rep
        else:
            i += 1

    if not groups:
        raise ValueError("No protein groups detected. Check the header format.")
    return groups


def wide_to_long(df_wide: pd.DataFrame) -> pd.DataFrame:
    groups = build_protein_groups(df_wide.columns, n_rep=3)
    recs = []
    for protein, rep_cols in groups.items():
        for ridx, c in enumerate(rep_cols, start=1):
            tmp = df_wide[["time", c]].copy()
            tmp = tmp.rename(columns={c: "DH"})
            tmp["protein"] = protein
            tmp["replicate"] = ridx
            recs.append(tmp)
    long_df = pd.concat(recs, ignore_index=True)
    long_df["DH"] = pd.to_numeric(long_df["DH"], errors="coerce")
    long_df = long_df.dropna(subset=["time", "DH"]).reset_index(drop=True)
    return long_df


# ======================
# Fitting
# ======================
def fit_single(x, y, alpha, maxfev=60000):
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    a_0 = float(max(np.max(y) - y0_0, 1e-6))
    b_0 = 0.05
    bounds = ([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf])
    popt, pcov = curve_fit(model_single, x, y, p0=[y0_0, a_0, b_0], bounds=bounds, maxfev=maxfev)
    yhat = model_single(x, *popt)
    r2, rmse, _ = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse


def fit_double(x, y, alpha, a_fracs, b_fast_list, b_slow_list, maxfev=120000):
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    amp_total = float(max(np.max(y) - y0_0, 1e-6))
    bounds = ([0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, np.inf, np.inf, np.inf, np.inf])

    best = None
    for frac in a_fracs:
        for bf in b_fast_list:
            for bs in b_slow_list:
                p0 = [y0_0, amp_total * frac, bf, amp_total * (1 - frac), bs]
                try:
                    popt, pcov = curve_fit(model_double, x, y, p0=p0, bounds=bounds, maxfev=maxfev)
                    popt, pcov = reorder_fast_slow(popt, pcov)
                    yhat = model_double(x, *popt)
                    _, _, ss_res = r2_rmse(y, yhat)
                    if (best is None) or (ss_res < best["ss_res"]):
                        best = {"popt": popt, "pcov": pcov, "ss_res": ss_res}
                except Exception:
                    pass

    if best is None:
        raise RuntimeError("Double-phase fit failed for all starting values.")
    popt, pcov = best["popt"], best["pcov"]
    yhat = model_double(x, *popt)
    r2, rmse, _ = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse


def fit_weibull(x, y, alpha, k_list, n_list, n_bounds=(0.2, 10.0), maxfev=120000):
    y0_0 = float(np.mean(y[x == 0])) if np.any(x == 0) else float(np.min(y))
    amp_total = float(max(np.max(y) - y0_0, 1e-6))

    bounds = ([0.0, 0.0, 0.0, float(n_bounds[0])], [np.inf, np.inf, np.inf, float(n_bounds[1])])

    best = None
    for k0 in k_list:
        for n0 in n_list:
            p0 = [y0_0, amp_total, float(k0), float(n0)]
            try:
                popt, pcov = curve_fit(model_weibull, x, y, p0=p0, bounds=bounds, maxfev=maxfev)
                yhat = model_weibull(x, *popt)
                _, _, ss_res = r2_rmse(y, yhat)
                if (best is None) or (ss_res < best['ss_res']):
                    best = {'popt': popt, 'pcov': pcov, 'ss_res': ss_res}
            except Exception:
                pass

    if best is None:
        raise RuntimeError('Weibull fit failed for all starting values.')

    popt, pcov = best['popt'], best['pcov']
    yhat = model_weibull(x, *popt)
    r2, rmse, _ = r2_rmse(y, yhat)
    lo, hi, dof = param_ci(popt, pcov, len(y), alpha=alpha)
    return popt, pcov, lo, hi, dof, r2, rmse


# ======================
# Plot helpers
# ======================
def base_scatter_mean(ax, df_sub, show_points=True, show_mean=True, t_shift=0.0, use_relative_x=False):
    x = (df_sub["time"] - t_shift) if use_relative_x else df_sub["time"]

    if show_points:
        ax.scatter(x, df_sub["DH"], s=10, alpha=0.55, color="0.35", label="replicates")

    if show_mean:
        mean_df = df_sub.groupby("time", as_index=False)["DH"].mean()
        x_mean = (mean_df["time"] - t_shift) if use_relative_x else mean_df["time"]
        ax.plot(x_mean, mean_df["DH"], marker="o", markersize=3.5, linewidth=1.0,
                color="black", label="mean")


def plot_single_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha,
                    t_shift=0.0, phase_label="0–120", show_points=True, show_mean=True, use_relative_x=False):
    popt, pcov, r2, n_obs = fit_pack
    t_grid_abs = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid_abs - float(t_shift)
    yhat, lo, hi = curve_ci_single(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean, t_shift=t_shift, use_relative_x=use_relative_x)

    x_plot = (t_grid_abs - t_shift) if use_relative_x else t_grid_abs
    ax.plot(x_plot, yhat, linewidth=2.0, color="tab:blue", label=f"single (R²={r2:.3f})")
    ax.fill_between(x_plot, lo, hi, alpha=0.22, color="tab:blue", linewidth=0)

    ax.set_title(f"{protein} - 单相拟合 ({phase_label})")
    ax.set_ylabel("DH")
    if use_relative_x:
        ax.set_xlabel("Time in phase (min)")
        ax.set_xlim(0, t_max - t_min)
    else:
        ax.set_xlabel("Time (min)")
        ax.set_xlim(t_min, t_max)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_double_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha,
                    t_shift=0.0, phase_label="0–120", show_points=True, show_mean=True, use_relative_x=False):
    popt, pcov, r2, n_obs = fit_pack
    t_grid_abs = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid_abs - float(t_shift)
    yhat, lo, hi = curve_ci_double(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean, t_shift=t_shift, use_relative_x=use_relative_x)

    x_plot = (t_grid_abs - t_shift) if use_relative_x else t_grid_abs
    ax.plot(x_plot, yhat, linewidth=2.0, color="tab:orange", label=f"double (R²={r2:.3f})")
    ax.fill_between(x_plot, lo, hi, alpha=0.22, color="tab:orange", linewidth=0)

    ax.set_title(f"{protein} - 双相拟合 ({phase_label})")
    ax.set_ylabel("DH")
    if use_relative_x:
        ax.set_xlabel("Time in phase (min)")
        ax.set_xlim(0, t_max - t_min)
    else:
        ax.set_xlabel("Time (min)")
        ax.set_xlim(t_min, t_max)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_weibull_fig(df_sub, protein, fit_pack, t_min, t_max, n_grid, alpha,
                     t_shift=0.0, phase_label="0–120", show_points=True, show_mean=True, use_relative_x=False):
    popt, pcov, r2, n_obs = fit_pack
    t_grid_abs = np.linspace(t_min, t_max, n_grid)
    t_rel = t_grid_abs - float(t_shift)
    yhat, lo, hi = curve_ci_weibull(t_rel, popt, pcov, n_obs, alpha=alpha)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base_scatter_mean(ax, df_sub, show_points, show_mean, t_shift=t_shift, use_relative_x=use_relative_x)

    x_plot = (t_grid_abs - t_shift) if use_relative_x else t_grid_abs
    ax.plot(x_plot, yhat, linewidth=2.0, color="tab:green", label=f"weibull (R²={r2:.3f})")
    ax.fill_between(x_plot, lo, hi, alpha=0.22, color="tab:green", linewidth=0)

    ax.set_title(f"{protein} - Weibull拟合 ({phase_label})")
    ax.set_ylabel("DH")
    if use_relative_x:
        ax.set_xlabel("Time in phase (min)")
        ax.set_xlim(0, t_max - t_min)
    else:
        ax.set_xlabel("Time (min)")
        ax.set_xlim(t_min, t_max)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_summary_fig(curves_dict, title, t_min, t_max, show_ci=False, model_color=None,
                     t_shift=0.0, use_relative_x=False):
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    for protein, (t_grid_abs, yhat, lo, hi) in curves_dict.items():
        x_plot = (t_grid_abs - t_shift) if use_relative_x else t_grid_abs
        line, = ax.plot(
            x_plot, yhat, linewidth=1.8, label=protein,
            color=(model_color.get(protein) if model_color else None)
        )
        if show_ci:
            ax.fill_between(x_plot, lo, hi, alpha=0.12, color=line.get_color(), linewidth=0)

    ax.set_title(title)
    ax.set_ylabel("DH (fitted)")
    if use_relative_x:
        ax.set_xlabel("Time in phase (min)")
        ax.set_xlim(0, t_max - t_min)
    else:
        ax.set_xlabel("Time (min)")
        ax.set_xlim(t_min, t_max)

    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_group_grid(proteins, plotter_func, ncols=3):
    n = len(proteins)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.6 * ncols, 3.4 * nrows))
    axes = np.array(axes).reshape(nrows, ncols)

    for i, protein in enumerate(proteins):
        r = i // ncols
        c = i % ncols
        ax = axes[r, c]
        plotter_func(ax, protein)

    for i in range(n, nrows * ncols):
        r = i // ncols
        c = i % ncols
        axes[r, c].axis("off")

    fig.tight_layout()
    return fig


# ======================
# Streamlit App
# ======================
st.set_page_config(page_title="胃期/肠期拟合交互作图", layout="wide")
font_used = set_chinese_font()

st.title("胃期 & 肠期（可选时间段）单相/双相/Weibull 拟合交互作图（含最优模型best与汇总导出）")

with st.sidebar:
    st.header("1) 数据输入")
    up = st.file_uploader("上传 CSV（童志胜 水解度.csv）", type=["csv"])
    st.caption("要求：每行=时间点；每3列=同一蛋白的3个重复（常见格式：蛋白名 + 两列空表头）。")

    st.header("2) 选择阶段与时间范围")
    phase = st.radio("阶段", ["胃期(0–120)", "肠期(125–240)"], horizontal=True)
    if phase.startswith("胃期"):
        phase_key = "gastric"
        default_min, default_max = 0.0, 120.0
    else:
        phase_key = "intestinal"
        default_min, default_max = 125.0, 240.0

    t_min = st.number_input("开始(min)", value=default_min, key=f"t_min_{phase_key}")
    t_max = st.number_input("结束(min)", value=default_max, key=f"t_max_{phase_key}")

    st.header("3) 拟合参数")
    alpha = st.number_input("显著性α（95%CI=0.05）", value=0.05, min_value=0.001, max_value=0.2, step=0.01)
    n_grid = st.slider("曲线插值点数", 100, 800, 300, 50)

    st.subheader("模型开关")
    enable_double = st.checkbox("双相指数（两指数）", value=(phase_key == "gastric"))
    enable_weibull = st.checkbox("Weibull（可出现不同曲率）", value=(phase_key == "intestinal"))

    if enable_double:
        st.subheader("双相多起点搜索（越大越慢）")
        a_fracs = st.multiselect("a分配比例 a_fracs", options=[0.7, 0.6, 0.5, 0.4, 0.3], default=[0.7, 0.5, 0.3])
        b_fast = st.multiselect("快相 b_fast_list", options=[0.30, 0.20, 0.15, 0.10, 0.08, 0.05], default=[0.20, 0.10, 0.05])
        b_slow = st.multiselect("慢相 b_slow_list", options=[0.03, 0.02, 0.015, 0.01, 0.008, 0.005], default=[0.02, 0.01, 0.005])
        maxfev_double = st.number_input("double maxfev", value=120000, step=10000)
    else:
        a_fracs, b_fast, b_slow, maxfev_double = [0.7, 0.5, 0.3], [0.20, 0.10, 0.05], [0.02, 0.01, 0.005], 120000

    if enable_weibull:
        with st.expander("Weibull 多起点 & 约束", expanded=False):
            k_list = st.multiselect("k0 列表", options=[0.005, 0.01, 0.02, 0.03, 0.05, 0.08], default=[0.01, 0.03, 0.05])
            n_list = st.multiselect("n0 列表", options=[0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0], default=[1.0, 1.5, 2.0])
            n_min = st.number_input("n 下界", value=0.2, min_value=0.01, max_value=5.0, step=0.1)
            n_max = st.number_input("n 上界", value=10.0, min_value=1.0, max_value=30.0, step=1.0)
            maxfev_weibull = st.number_input("weibull maxfev", value=120000, step=10000)
    else:
        k_list, n_list, n_min, n_max, maxfev_weibull = [0.01, 0.03, 0.05], [1.0, 1.5, 2.0], 0.2, 10.0, 120000

    st.header("4) 显示/导出")
    use_relative_x = st.checkbox("X轴显示阶段内相对时间（推荐）", value=True)
    show_points = st.checkbox("单蛋白图显示散点(3重复)", value=True)
    show_mean = st.checkbox("单蛋白图显示均值点", value=True)
    summary_show_ci = st.checkbox("汇总图显示CI带（很多蛋白会很糊）", value=False)

    st.divider()
    run_btn = st.button("开始拟合并生成图", type="primary")


if up is None:
    st.info("先在左侧上传 CSV 文件。")
    st.stop()

# Load & parse
try:
    df_wide = read_wide_csv_from_bytes(up.getvalue())
    df_long = wide_to_long(df_wide)
    detected_groups = build_protein_groups(df_wide.columns, n_rep=3)
except Exception as e:
    st.error(f"读取/解析CSV失败：{e}")
    st.stop()

# Debug expander
with st.expander("（可选）查看读取结果预览 / 识别到的蛋白列分组", expanded=False):
    st.write("Wide 表预览：")
    st.dataframe(df_wide.head(8), use_container_width=True)
    st.write("识别到的蛋白分组（每个蛋白对应3列重复）：")
    st.json({k: v for k, v in list(detected_groups.items())[:30]})

# Phase filter
t_min_f = float(t_min)
t_max_f = float(t_max)
if t_max_f <= t_min_f:
    st.error("结束时间必须大于开始时间")
    st.stop()

df_phase = df_long[(df_long["time"] >= t_min_f) & (df_long["time"] <= t_max_f)].copy()
proteins_all = sorted(df_phase["protein"].unique().tolist())

if len(proteins_all) == 0:
    st.error("在设定时间范围内没有数据，请检查时间范围或数据。")
    st.stop()

phase_label = f"{phase} | {t_min_f:g}–{t_max_f:g} min"
st.caption(f"已识别蛋白数量：{len(proteins_all)}；字体：{font_used if font_used else '未找到中文字体(可能会方块)'}")

# Session state storage
if "fits_done" not in st.session_state:
    st.session_state.fits_done = False
if "cache_key" not in st.session_state:
    st.session_state.cache_key = None
if "fit_cache" not in st.session_state:
    st.session_state.fit_cache = {}  # protein -> dict(model + best)
if "curves" not in st.session_state:
    st.session_state.curves = {}  # model -> dict(protein -> curve)
if "tables" not in st.session_state:
    st.session_state.tables = {}


def make_cache_key():
    return (
        phase_key,
        round(t_min_f, 6),
        round(t_max_f, 6),
        round(float(alpha), 6),
        int(n_grid),
        bool(enable_double),
        bool(enable_weibull),
        tuple(a_fracs),
        tuple(b_fast),
        tuple(b_slow),
        int(maxfev_double),
        tuple(k_list),
        tuple(n_list),
        round(float(n_min), 6),
        round(float(n_max), 6),
        int(maxfev_weibull),
        len(up.getvalue()),
    )


cache_key = make_cache_key()
if st.session_state.cache_key != cache_key:
    st.session_state.fits_done = False


def do_fitting():
    progress = st.progress(0.0, text="拟合中...")
    r2_rows, single_rows, double_rows, weibull_rows = [], [], [], []
    fit_cache = {}
    curves = {"single": {}, "double": {}, "weibull": {}, "best": {}}

    cmap = plt.get_cmap("tab20")
    color_map = {p: cmap(i % 20) for i, p in enumerate(proteins_all)}

    t0 = time.perf_counter()
    t_shift = t_min_f  # phase start -> 0

    t_grid_abs = np.linspace(t_min_f, t_max_f, int(n_grid))
    t_grid_rel = t_grid_abs - t_shift

    for i, protein in enumerate(proteins_all, 1):
        sub = df_phase[df_phase["protein"] == protein].copy()
        x_abs = sub["time"].to_numpy(float)
        x = x_abs - t_shift
        y = sub["DH"].to_numpy(float)
        n_obs = len(y)

        fit_cache[protein] = {"errors": {}}

        # --- single (must) ---
        try:
            popt_s, pcov_s, lo_s, hi_s, dof_s, r2_s, rmse_s = fit_single(x, y, alpha=float(alpha))
            fit_pack_s = (popt_s, pcov_s, r2_s, n_obs)
            fit_cache[protein]["single"] = fit_pack_s

            yhat_s, lo_curve_s, hi_curve_s = curve_ci_single(t_grid_rel, popt_s, pcov_s, n_obs, alpha=float(alpha))
            curves["single"][protein] = (t_grid_abs, yhat_s, lo_curve_s, hi_curve_s)

            single_rows.append({
                "protein": protein, "n_obs": n_obs, "dof": dof_s,
                "y0": popt_s[0], "y0_ci_lo": lo_s[0], "y0_ci_hi": hi_s[0],
                "a": popt_s[1], "a_ci_lo": lo_s[1], "a_ci_hi": hi_s[1],
                "b": popt_s[2], "b_ci_lo": lo_s[2], "b_ci_hi": hi_s[2],
            })
        except Exception as e:
            fit_cache[protein]["errors"]["single"] = str(e)
            r2_rows.append({
                "protein": protein, "n_obs": n_obs,
                "R2_single": np.nan, "RMSE_single": np.nan,
                "best_model": "single", "best_R2": np.nan
            })
            progress.progress(i / len(proteins_all), text=f"拟合中... {i}/{len(proteins_all)}：{protein}（single失败）")
            continue

        r2_row = {
            "protein": protein,
            "n_obs": n_obs,
            "R2_single": r2_s,
            "RMSE_single": rmse_s,
        }

        # --- double (optional) ---
        if enable_double:
            try:
                popt_d, pcov_d, lo_d, hi_d, dof_d, r2_d, rmse_d = fit_double(
                    x, y, alpha=float(alpha),
                    a_fracs=a_fracs, b_fast_list=b_fast, b_slow_list=b_slow, maxfev=int(maxfev_double)
                )
                fit_pack_d = (popt_d, pcov_d, r2_d, n_obs)
                fit_cache[protein]["double"] = fit_pack_d

                yhat_d, lo_curve_d, hi_curve_d = curve_ci_double(t_grid_rel, popt_d, pcov_d, n_obs, alpha=float(alpha))
                curves["double"][protein] = (t_grid_abs, yhat_d, lo_curve_d, hi_curve_d)

                r2_row.update({"R2_double": r2_d, "RMSE_double": rmse_d})
                double_rows.append({
                    "protein": protein, "n_obs": n_obs, "dof": dof_d,
                    "y0": popt_d[0], "y0_ci_lo": lo_d[0], "y0_ci_hi": hi_d[0],
                    "a1": popt_d[1], "a1_ci_lo": lo_d[1], "a1_ci_hi": hi_d[1],
                    "b1": popt_d[2], "b1_ci_lo": lo_d[2], "b1_ci_hi": hi_d[2],
                    "a2": popt_d[3], "a2_ci_lo": lo_d[3], "a2_ci_hi": hi_d[3],
                    "b2": popt_d[4], "b2_ci_lo": lo_d[4], "b2_ci_hi": hi_d[4],
                })
            except Exception as e:
                fit_cache[protein]["errors"]["double"] = str(e)
                r2_row.update({"R2_double": np.nan, "RMSE_double": np.nan})

        # --- weibull (optional) ---
        if enable_weibull:
            try:
                popt_w, pcov_w, lo_w, hi_w, dof_w, r2_w, rmse_w = fit_weibull(
                    x, y, alpha=float(alpha),
                    k_list=k_list, n_list=n_list, n_bounds=(float(n_min), float(n_max)), maxfev=int(maxfev_weibull)
                )
                fit_pack_w = (popt_w, pcov_w, r2_w, n_obs)
                fit_cache[protein]["weibull"] = fit_pack_w

                yhat_w, lo_curve_w, hi_curve_w = curve_ci_weibull(t_grid_rel, popt_w, pcov_w, n_obs, alpha=float(alpha))
                curves["weibull"][protein] = (t_grid_abs, yhat_w, lo_curve_w, hi_curve_w)

                r2_row.update({"R2_weibull": r2_w, "RMSE_weibull": rmse_w})
                weibull_rows.append({
                    "protein": protein, "n_obs": n_obs, "dof": dof_w,
                    "y0": popt_w[0], "y0_ci_lo": lo_w[0], "y0_ci_hi": hi_w[0],
                    "a": popt_w[1], "a_ci_lo": lo_w[1], "a_ci_hi": hi_w[1],
                    "k": popt_w[2], "k_ci_lo": lo_w[2], "k_ci_hi": hi_w[2],
                    "n": popt_w[3], "n_ci_lo": lo_w[3], "n_ci_hi": hi_w[3],
                })
            except Exception as e:
                fit_cache[protein]["errors"]["weibull"] = str(e)
                r2_row.update({"R2_weibull": np.nan, "RMSE_weibull": np.nan})

        # --- choose best by R2 ---
        r2_map = {"single": r2_row.get("R2_single")}
        if enable_double:
            r2_map["double"] = r2_row.get("R2_double")
        if enable_weibull:
            r2_map["weibull"] = r2_row.get("R2_weibull")

        best_model_key, best_r2 = choose_best_model_by_r2(r2_map)
        fit_cache[protein]["best_model"] = best_model_key
        r2_row["best_model"] = best_model_key
        r2_row["best_R2"] = best_r2

        if best_model_key in curves and protein in curves[best_model_key]:
            curves["best"][protein] = curves[best_model_key][protein]
        else:
            curves["best"][protein] = curves["single"][protein]

        r2_rows.append(r2_row)
        progress.progress(i / len(proteins_all), text=f"拟合中... {i}/{len(proteins_all)}：{protein}（best={best_model_key}）")

    progress.empty()

    df_r2 = pd.DataFrame(r2_rows).sort_values("protein")
    df_s = pd.DataFrame(single_rows).sort_values("protein")
    df_d = pd.DataFrame(double_rows).sort_values("protein") if enable_double else None
    df_w = pd.DataFrame(weibull_rows).sort_values("protein") if enable_weibull else None

    if "best_model" in df_r2.columns:
        df_best_count = df_r2["best_model"].value_counts(dropna=False).rename_axis("best_model").reset_index(name="count")
    else:
        df_best_count = pd.DataFrame(columns=["best_model", "count"])

    st.session_state.fit_cache = fit_cache
    st.session_state.curves = curves
    st.session_state.tables = {
        "r2": df_r2,
        "single": df_s,
        "double": df_d,
        "weibull": df_w,
        "best_count": df_best_count,
        "color_map": color_map
    }
    st.session_state.fits_done = True
    st.session_state.cache_key = cache_key

    st.success(f"拟合完成，用时 {time.perf_counter() - t0:.2f}s")


if run_btn or (not st.session_state.fits_done):
    with st.spinner("正在拟合（双相/Weibull 可能较慢）..."):
        do_fitting()

# =====================
# UI Tabs
# =====================
models_available = ["最优", "单相"]
if enable_double:
    models_available.append("双相")
if enable_weibull:
    models_available.append("Weibull")

tab1, tab2, tab3 = st.tabs(["单蛋白图（可下载）", "自选组图合成（可下载）", "结果表（R²/CI/最优汇总，可下载）"])


def resolve_model_for_protein(pack: dict, choice_cn: str):
    """
    choice_cn: "最优"/"单相"/"双相"/"Weibull"
    returns (model_key, model_cn_label)
    """
    if choice_cn == "最优":
        mk = pack.get("best_model", "single")
        cn = {"single": "单相", "double": "双相", "weibull": "Weibull"}.get(mk, "单相")
        return mk, f"最优({cn})"
    if choice_cn == "单相":
        return "single", "单相"
    if choice_cn == "双相":
        return "double", "双相"
    return "weibull", "Weibull"


with tab1:
    st.subheader(f"单蛋白拟合（{phase_label}）")

    colA, colB = st.columns([1, 2])
    with colA:
        model_choice = st.radio("选择模型图类型", models_available, horizontal=True)
        chosen = st.multiselect("选择要查看的蛋白（可多选）", proteins_all, default=proteins_all[:min(6, len(proteins_all))])
        st.caption("提示：选“最优”时，每个蛋白可能使用不同模型（按R²最大者）。")

    with colB:
        if not chosen:
            st.info("请在左侧选择至少一个蛋白。")
        else:
            want_zip = st.checkbox("把当前选择的图打包成ZIP下载", value=False)

            zip_bytes = io.BytesIO()
            zf = zipfile.ZipFile(zip_bytes, mode="w", compression=zipfile.ZIP_DEFLATED)

            for protein in chosen:
                sub = df_phase[df_phase["protein"] == protein].copy()
                pack = st.session_state.fit_cache.get(protein, {})

                model_key, label_cn = resolve_model_for_protein(pack, model_choice)

                if model_key not in pack:
                    err = pack.get("errors", {}).get(model_key, "该模型未拟合或拟合失败")
                    st.warning(f"{protein}：{label_cn} 无法绘图（{err}）")
                    st.divider()
                    continue

                fit_pack = pack[model_key]

                if model_key == "single":
                    fig = plot_single_fig(
                        sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                        t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean,
                        use_relative_x=use_relative_x
                    )
                elif model_key == "double":
                    fig = plot_double_fig(
                        sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                        t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean,
                        use_relative_x=use_relative_x
                    )
                else:
                    fig = plot_weibull_fig(
                        sub, protein, fit_pack, t_min_f, t_max_f, int(n_grid), float(alpha),
                        t_shift=t_min_f, phase_label=phase_label, show_points=show_points, show_mean=show_mean,
                        use_relative_x=use_relative_x
                    )

                png = fig_to_png_bytes(fig)
                fname = f"{safe_filename(protein)}_{phase_key}_{model_key if model_choice!='最优' else 'best-'+model_key}.png"

                st.image(png, caption=f"{protein} - {label_cn} - {phase_label}", use_container_width=True)
                st.download_button(
                    label=f"下载：{protein}（{label_cn}图）",
                    data=png,
                    file_name=fname,
                    mime="image/png"
                )

                if want_zip:
                    zf.writestr(fname, png)

                st.divider()

            if want_zip:
                zf.close()
                zip_bytes.seek(0)
                st.download_button(
                    "下载当前选择的图（ZIP）",
                    data=zip_bytes.getvalue(),
                    file_name=f"selected_{phase_key}_{model_choice}.zip",
                    mime="application/zip"
                )


with tab2:
    st.subheader("自选组图：勾选蛋白 → 生成 grid 组图 → 下载")

    c1, c2 = st.columns([1, 2])
    with c1:
        grid_model = st.radio("组图类型", models_available, horizontal=True, key="grid_model_choice")
        grid_proteins = st.multiselect("选择要合成组图的蛋白", proteins_all, default=proteins_all[:min(8, len(proteins_all))])
        ncols = st.slider("组图列数 ncols", 2, 6, 4, 1)
        st.caption("选“最优”时，每格按该蛋白R²最优模型绘制。")

    with c2:
        if not grid_proteins:
            st.info("请选择至少一个蛋白。")
        else:
            def plotter(ax, protein):
                sub = df_phase[df_phase["protein"] == protein].copy()
                base_scatter_mean(ax, sub, show_points, show_mean, t_shift=t_min_f, use_relative_x=use_relative_x)

                t_grid_abs = np.linspace(t_min_f, t_max_f, int(n_grid))
                t_grid_rel = t_grid_abs - t_min_f

                pack = st.session_state.fit_cache.get(protein, {})
                model_key, label_cn = resolve_model_for_protein(pack, grid_model)

                if model_key not in pack:
                    ax.set_title(f"{protein}\n({label_cn}失败)", fontsize=10)
                    if use_relative_x:
                        ax.set_xlim(0, t_max_f - t_min_f)
                    else:
                        ax.set_xlim(t_min_f, t_max_f)
                    ax.grid(alpha=0.25)
                    return

                popt, pcov, r2, n_obs = pack[model_key]
                if model_key == "single":
                    yhat, lo, hi = curve_ci_single(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    color = "tab:blue"
                elif model_key == "double":
                    yhat, lo, hi = curve_ci_double(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    color = "tab:orange"
                else:
                    yhat, lo, hi = curve_ci_weibull(t_grid_rel, popt, pcov, n_obs, alpha=float(alpha))
                    color = "tab:green"

                x_plot = (t_grid_abs - t_min_f) if use_relative_x else t_grid_abs
                ax.plot(x_plot, yhat, linewidth=2.0, color=color)
                ax.fill_between(x_plot, lo, hi, alpha=0.22, color=color, linewidth=0)

                ax.set_title(f"{protein}\n{label_cn}", fontsize=10)
                if use_relative_x:
                    ax.set_xlim(0, t_max_f - t_min_f)
                else:
                    ax.set_xlim(t_min_f, t_max_f)
                ax.grid(alpha=0.25)

            fig = plot_group_grid(grid_proteins, plotter_func=plotter, ncols=int(ncols))
            png = fig_to_png_bytes(fig)

            st.image(png, caption=f"{grid_model} 组图（{phase_label}, n={len(grid_proteins)}）", use_container_width=True)
            st.download_button(
                "下载组图 PNG",
                data=png,
                file_name=f"group_{phase_key}_{grid_model}_{len(grid_proteins)}.png",
                mime="image/png"
            )


with tab3:
    st.subheader("结果表：R² & 参数95%CI（含最优模型best与汇总导出）")

    df_r2 = st.session_state.tables["r2"]
    df_s = st.session_state.tables["single"]
    df_d = st.session_state.tables["double"]
    df_w = st.session_state.tables["weibull"]
    df_best_count = st.session_state.tables["best_count"]
    color_map = st.session_state.tables["color_map"]

    st.markdown("### R² 对比（含 best_model / best_R2）")
    st.dataframe(df_r2, use_container_width=True)

    st.markdown("### 最优模型分布（按R²最大者）")
    st.dataframe(df_best_count, use_container_width=True)

    st.markdown("### 单相参数 + 95%CI")
    st.dataframe(df_s, use_container_width=True)

    if enable_double and df_d is not None:
        st.markdown("### 双相参数 + 95%CI")
        st.dataframe(df_d, use_container_width=True)

    if enable_weibull and df_w is not None:
        st.markdown("### Weibull 参数 + 95%CI")
        st.dataframe(df_w, use_container_width=True)

    def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.download_button("下载 R2 CSV", data=df_to_csv_bytes(df_r2), file_name=f"{phase_key}_R2_comparison_with_best.csv", mime="text/csv")
    with c2:
        st.download_button("下载 best分布 CSV", data=df_to_csv_bytes(df_best_count), file_name=f"{phase_key}_best_model_count.csv", mime="text/csv")
    with c3:
        st.download_button("下载 单相参数CI CSV", data=df_to_csv_bytes(df_s), file_name=f"{phase_key}_single_params_CI.csv", mime="text/csv")
    with c4:
        if enable_double and df_d is not None:
            st.download_button("下载 双相参数CI CSV", data=df_to_csv_bytes(df_d), file_name=f"{phase_key}_double_params_CI.csv", mime="text/csv")
    with c5:
        if enable_weibull and df_w is not None:
            st.download_button("下载 Weibull参数CI CSV", data=df_to_csv_bytes(df_w), file_name=f"{phase_key}_weibull_params_CI.csv", mime="text/csv")

    st.divider()
    st.markdown("### 汇总曲线图（按需选择生成/导出）")

    # 1) 可用汇总图列表
    model_blocks = []
    model_blocks.append(("best", "最优模型(best, R²最大)", "summary_best"))
    model_blocks.append(("single", "单相", "summary_single"))
    if enable_double:
        model_blocks.append(("double", "双相", "summary_double"))
    if enable_weibull:
        model_blocks.append(("weibull", "Weibull", "summary_weibull"))

    label_map = {mname: (mkey, fname_key) for (mkey, mname, fname_key) in model_blocks}
    options = list(label_map.keys())

    # 2) 选择 + 按钮（只有按按钮才生成）
    default_sel = ["最优模型(best, R²最大)"] if "最优模型(best, R²最大)" in options else options[:1]
    selected = st.multiselect("选择要生成/导出的汇总图", options=options, default=default_sel)

    gen_btn = st.button("生成所选汇总图预览", type="primary")

    # 用 session_state 记住上一次生成的选择，避免每次rerun都重画一堆
    if "summary_selected" not in st.session_state:
        st.session_state.summary_selected = []
    if gen_btn:
        st.session_state.summary_selected = selected

    to_render = st.session_state.summary_selected

    if not to_render:
        st.info("请选择至少一种汇总图，然后点击【生成所选汇总图预览】。")
    else:
        want_zip_sel = st.checkbox("把已生成的这些汇总图打包成ZIP下载", value=False)
        zip_bytes = io.BytesIO()
        zf = zipfile.ZipFile(zip_bytes, mode="w", compression=zipfile.ZIP_DEFLATED) if want_zip_sel else None

        for mname in to_render:
            mkey, fname_key = label_map[mname]

            fig_sum = plot_summary_fig(
                st.session_state.curves[mkey],
                title=f"{phase_label} {mname} 拟合曲线汇总",
                t_min=t_min_f, t_max=t_max_f,
                show_ci=summary_show_ci,
                model_color=color_map,
                t_shift=t_min_f,
                use_relative_x=use_relative_x
            )
            png = fig_to_png_bytes(fig_sum)
            out_name = f"{phase_key}_{fname_key}_all.png"

            st.image(png, caption=mname, use_container_width=True)
            st.download_button(
                f"下载：{mname} PNG",
                data=png,
                file_name=out_name,
                mime="image/png",
                key=f"dl_{phase_key}_{fname_key}_{mkey}"
            )

            if zf is not None:
                zf.writestr(out_name, png)

            st.divider()

        if zf is not None:
            zf.close()
            zip_bytes.seek(0)
            st.download_button(
                "下载：所选汇总图ZIP",
                data=zip_bytes.getvalue(),
                file_name=f"{phase_key}_selected_summary_plots.zip",
                mime="application/zip"
            )

    st.divider()
    want_sum_zip = st.checkbox("一键打包下载：所有汇总图（PNG，含最优/单相/双相/Weibull）", value=False)
    if want_sum_zip:
        zip_bytes = io.BytesIO()
        zf = zipfile.ZipFile(zip_bytes, mode="w", compression=zipfile.ZIP_DEFLATED)

        for mkey, mname, fname_key in model_blocks:
            fig_sum = plot_summary_fig(
                st.session_state.curves[mkey],
                title=f"{phase_label} {mname} 拟合曲线汇总",
                t_min=t_min_f, t_max=t_max_f,
                show_ci=summary_show_ci,
                model_color=color_map,
                t_shift=t_min_f,
                use_relative_x=use_relative_x
            )
            png = fig_to_png_bytes(fig_sum)
            zf.writestr(f"{phase_key}_{fname_key}_all.png", png)

        zf.close()
        zip_bytes.seek(0)
        st.download_button(
            "下载：所有汇总图ZIP",
            data=zip_bytes.getvalue(),
            file_name=f"{phase_key}_summary_plots.zip",
            mime="application/zip"
        )
