"""
DTU B.Sc. Mechanical Engineering — VAM Compression Data Processing & Statistical Analysis
-----------------------------------------------------------------------------------------
Experimental setup encoded:
  - Compression plate grip deadweight on load cell : 610.0 N (subtracted)
  - Initial contact preload                        : ~100-144 N (logged before toe shift)
  - Constant crosshead speed (all 10 tests)        : 2.0 mm/min
  - ASTM D695 Annex A1 toe compensation            : Removes platen-seating offset (d_toe)
  - Group mean caliper dimensions (D, H)           : Used for Engineering Stress & Strain
  - Statistical significance (p-value analysis)    : Two-tailed Welch's t-test (alpha = 0.05)
      * Photoinitiator effect : HPI (n=6) vs. LPI (n=4)
      * Intensity effect      : HPI-HI (n=3) vs. HPI-LI (n=3)
        (Unconfounded within HPI; LPI-LI has n=1 so LPI-HI vs. LPI-LI cannot be tested
         and naive pooled HI vs. LI is confounded by the unbalanced HPI:LPI ratio.)

Outputs (in output_compression_v4/figures/):
  - Diagram_1..5 (.png at 300 DPI + vector .pdf)      : Force vs. Displacement
  - StressStrain_1..5 (.png at 300 DPI + vector .pdf) : Engineering Stress vs. Strain
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Compatibility helper for NumPy 1.x (trapz) and NumPy 2.x (trapezoid)
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


# =============================================================================
# 1. EXPERIMENTAL & PROCESSING CONFIGURATION
# =============================================================================
DATA_DIR = Path(".")                          # Folder containing the 10 .dat files
OUT_DIR = Path("output_compression")          # Output directory for figures
FIG_DIR = OUT_DIR / "figures"

GRIP_OFFSET_N = 610.0                         # Compression plate grip deadweight [N]
NOMINAL_SPEED_MM_MIN = 2.0                    # Constant crosshead speed [mm/min]
GRID_STEP_MM = 0.01                           # Common displacement grid step [mm]
STRAIN_GRID_STEP_PCT = 0.05                   # Common engineering strain grid step [%]
PLOT_IN_KN = False                            # True -> Force [kN]; False -> Force [N]
SHOW_SD_BANDS = True                          # Translucent +/- 1 SD shading in group averages
ANNOTATE_ENDPOINTS = True                     # Marks fracture/stop endpoints on individual plots
STOP_AVG_BEFORE_FRACTURE = True               # Ends group mean curves before first fracture
SHOW_STRAIN_15_GUIDE = True                   # Adds vertical 15% strain reference line on SS plots

# ASTM D695 Annex A1 toe compensation (removes platen-seating / non-flat end offset):
#   "linearize"  -> Shifts displacement by -d_toe AND replaces the non-linear seating toe
#                   below the linear window with the ASTM D695 linear projection to (0, 0).
#   "shift_only" -> Shifts displacement by -d_toe only (keeps raw curved toe for d >= 0).
#   "none"       -> Disables toe compensation (raw displacement starting at 0 mm).
TOE_COMPENSATION_MODE = "linearize"
LINEAR_WINDOW_MM = 0.30                       # Rolling window for steepest elastic slope [mm]
LINEAR_SEARCH_MAX_D_MM = 2.5                  # Max raw displacement to search for linear region [mm]

# Parameter groups mapped to (sample_label, raw_dat_filename)
GROUPS = {
    "HPI-HI": [
        ("HPI-HI 1", "HPIHI1.dat"),
        ("HPI-HI 2", "HPIHI2.dat"),
        ("HPI-HI 3", "HPIHI3.dat"),
    ],
    "HPI-LI": [
        ("HPI-LI 1", "HPILI1.dat"),
        ("HPI-LI 2", "HPILI2.dat"),
        ("HPI-LI 3", "HPILI3.dat"),
    ],
    "LPI-HI": [
        ("LPI-HI 1", "LPIHI1.dat"),
        ("LPI-HI 2", "LPIHI2.dat"),
        ("LPI-HI 3", "LPIHI3.dat"),
    ],
    "LPI-LI": [
        ("LPI-LI 1", "LPILI1.dat"),
    ],
}

# Group mean post-cured caliper dimensions [mm] (overall mean across Top/Mid/Bot & Height)
GROUP_GEOMETRY = {
    "HPI-HI": {"D_mm": 12.0867, "H_mm": 23.6625},
    "HPI-LI": {"D_mm": 12.0850, "H_mm": 23.6650},
    "LPI-HI": {"D_mm": 11.8207, "H_mm": 23.8080},
    "LPI-LI": {"D_mm": 11.4108, "H_mm": 24.0850},
}

SAMPLE_META = {
    "HPI-HI 1": {"outcome": "Full fracture",                        "category": "full"},
    "HPI-HI 2": {"outcome": "Partial fracture",                     "category": "partial"},
    "HPI-HI 3": {"outcome": "Full fracture",                        "category": "full"},
    "HPI-LI 1": {"outcome": "Full fracture",                        "category": "full"},
    "HPI-LI 2": {"outcome": "Full fracture",                        "category": "full"},
    "HPI-LI 3": {"outcome": "Full fracture",                        "category": "full"},
    "LPI-HI 1": {"outcome": "Full fracture",                        "category": "full"},
    "LPI-HI 2": {"outcome": "Partial fracture",                     "category": "partial"},
    "LPI-HI 3": {"outcome": "No fracture (program stopped)",        "category": "stopped"},
    "LPI-LI 1": {"outcome": "Partial fracture",                     "category": "partial"},
}

ENDPOINT_MARKERS = {
    "full":    "X",   # Full fracture
    "shatter": "X",   # Full shatter
    "partial": "o",   # Partial fracture
    "stopped": "s",   # Unexpected program stop (no fracture)
}

GROUP_COLORS = {
    "HPI-HI": ["#08306B", "#2171B5", "#6BAED6"],  # Blues
    "HPI-LI": ["#00441B", "#238B45", "#74C476"],  # Greens
    "LPI-HI": ["#7F2704", "#D94801", "#FD8D3C"],  # Oranges
    "LPI-LI": ["#54278F"],                         # Purple
}
AVG_COLORS = {
    "HPI-HI": "#08519C",
    "HPI-LI": "#006D2C",
    "LPI-HI": "#D94801",
    "LPI-LI": "#54278F",
}


# =============================================================================
# 2. PARSING, CLEANING & MECHANICS HELPERS
# =============================================================================
def fit_linear_elastic_region(
    df: pd.DataFrame,
    window_mm: float = LINEAR_WINDOW_MM,
    max_search_d: float = LINEAR_SEARCH_MAX_D_MM,
) -> tuple[float, float, float, float, float]:
    """
    Find the steepest linear elastic slope dF/dd [N/mm] over a rolling displacement
    window in the initial loading region (ASTM D695 Annex A1 toe compensation).
    """
    sub = df[df["Disp_mm"] <= max_search_d]
    if len(sub) < 20:
        return np.nan, np.nan, 0.0, np.nan, np.nan

    ordered = (
        sub[["Disp_mm", "Force_N"]]
        .groupby("Disp_mm", as_index=False)["Force_N"]
        .mean()
        .sort_values("Disp_mm")
    )
    grid = np.arange(0.0, float(ordered["Disp_mm"].max()), 0.01)
    y = np.interp(grid, ordered["Disp_mm"].to_numpy(), ordered["Force_N"].to_numpy())
    w = int(round(window_mm / 0.01))
    if len(grid) <= w:
        return np.nan, np.nan, 0.0, np.nan, np.nan

    best_slope = -1.0
    best_b = 0.0
    best_d0, best_d1 = np.nan, np.nan
    for i in range(0, len(grid) - w):
        slope, b = np.polyfit(grid[i : i + w], y[i : i + w], 1)
        if slope > best_slope:
            best_slope = float(slope)
            best_b = float(b)
            best_d0, best_d1 = float(grid[i]), float(grid[i + w])

    d_toe = -best_b / best_slope if best_slope > 0 else 0.0
    return best_slope, best_b, float(d_toe), best_d0, best_d1


def load_mts_dat(filepath: Path, d_mean_mm: float, h_mean_mm: float) -> tuple[pd.DataFrame, dict]:
    """
    Parse an MTS MultiPurpose TestWare .dat file, subtract the 610 N grip deadweight,
    apply ASTM D695 Annex A1 toe compensation, compute engineering stress [MPa] and
    engineering strain [%], and extract all key ASTM D695 mechanical metrics.
    """
    rows = []
    with open(filepath, "r", encoding="latin-1") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 3:
                continue
            try:
                t = float(parts[0].replace(",", "."))
                d = float(parts[1].replace(",", "."))
                force = float(parts[2].replace(",", "."))
                rows.append((t, d, force))
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"No numeric data found in {filepath}")

    df = pd.DataFrame(rows, columns=["Time_s", "Disp_raw_mm", "Force_raw_N"])

    # Flip signs to first quadrant (+Disp, +Force) and subtract 610 N grip weight
    df["Disp_mm"] = -(df["Disp_raw_mm"] - df["Disp_raw_mm"].iloc[0])
    df["Force_N"] = -df["Force_raw_N"] - GRIP_OFFSET_N

    # Step 1: Trim post-stop constant-displacement hold (e.g., LPI-HI 3 unexpected stop)
    idx_dmax = int(df["Disp_mm"].idxmax())
    df = df.iloc[: idx_dmax + 1].copy().reset_index(drop=True)

    # Record raw preload and verified crosshead speed before modifying displacement
    raw_preload_n = float(df["Force_N"].iloc[0])
    n = len(df)
    i1, i2 = int(0.10 * n), int(0.50 * n)
    measured_speed = float(
        (df["Disp_mm"].iloc[i2] - df["Disp_mm"].iloc[i1])
        / (df["Time_s"].iloc[i2] - df["Time_s"].iloc[i1])
        * 60.0
    )

    # Step 2: Locate peak force and detect fracture onset (explosive or progressive)
    idx_peak = int(df["Force_N"].idxmax())
    peak_force = float(df["Force_N"].iloc[idx_peak])
    dF = df["Force_N"].diff()

    fracture_steps = df.index[
        (df.index > idx_peak)
        & ((dF < -0.08 * peak_force) | (df["Force_N"] < 0.80 * peak_force))
    ]
    if len(fracture_steps) > 0:
        idx_pre_fracture = int(fracture_steps[0]) - 1
    else:
        idx_pre_fracture = len(df) - 1

    # Step 3: Trim empty post-shatter travel (once load drops <= 50 N after peak)
    post_peak_zero = df.index[(df.index > idx_peak) & (df["Force_N"] <= 50.0)]
    if len(post_peak_zero) > 0:
        idx_cut = int(post_peak_zero[0])
        df = df.iloc[: idx_cut + 1].copy().reset_index(drop=True)

        if df.loc[idx_cut, "Force_N"] < 0.0:
            df.loc[idx_cut, "Force_N"] = 0.0

        if idx_cut > 0:
            d_prev = df.loc[idx_cut - 1, "Disp_mm"]
            d_curr = df.loc[idx_cut, "Disp_mm"]
            if d_curr < d_prev or (d_curr - d_prev) > 0.02:
                df.loc[idx_cut, "Disp_mm"] = d_prev

    df["Force_N"] = df["Force_N"].clip(lower=0.0)
    pre_fracture_d_raw = float(df["Disp_mm"].iloc[min(idx_pre_fracture, len(df) - 1)])

    # Step 4: Fit linear elastic region & apply ASTM D695 Annex A1 toe compensation
    slope_n_mm, _, d_toe, d_lin0_raw, d_lin1_raw = fit_linear_elastic_region(df)

    if TOE_COMPENSATION_MODE == "none":
        applied_offset = 0.0
        d_join = max(d_lin0_raw, 0.0)
    elif TOE_COMPENSATION_MODE == "shift_only":
        applied_offset = d_toe
        df["Disp_mm"] = df["Disp_mm"] - applied_offset
        d_join = max(d_lin0_raw - applied_offset, 0.0)
        f_at_zero = float(np.interp(0.0, df["Disp_mm"].to_numpy(), df["Force_N"].to_numpy()))
        df = df[df["Disp_mm"] > 0.0].copy().reset_index(drop=True)
        zero_row = pd.DataFrame({
            "Time_s": [np.nan],
            "Disp_raw_mm": [np.nan],
            "Force_raw_N": [np.nan],
            "Disp_mm": [0.0],
            "Force_N": [f_at_zero],
        })
        df = pd.concat([zero_row, df], ignore_index=True)
    elif TOE_COMPENSATION_MODE == "linearize":
        applied_offset = d_toe
        df["Disp_mm"] = df["Disp_mm"] - applied_offset
        d_join = max(d_lin0_raw - applied_offset, 0.0)

        df_real = df[df["Disp_mm"] >= d_join].copy().reset_index(drop=True)
        d_toe_seg = np.arange(0.0, d_join, 0.005)
        toe_df = pd.DataFrame({
            "Time_s": np.nan,
            "Disp_raw_mm": np.nan,
            "Force_raw_N": np.nan,
            "Disp_mm": d_toe_seg,
            "Force_N": slope_n_mm * d_toe_seg,
        })
        df = pd.concat([toe_df, df_real], ignore_index=True)
    else:
        raise ValueError(f"Unknown TOE_COMPENSATION_MODE: {TOE_COMPENSATION_MODE}")

    # Step 5: Compute Engineering Stress [MPa] and Engineering Strain [%]
    area_mm2 = float(np.pi / 4.0 * (d_mean_mm ** 2))
    df["Strain_pct"] = (df["Disp_mm"] / h_mean_mm) * 100.0
    df["Stress_MPa"] = df["Force_N"] / area_mm2

    # Apparent Compressive Modulus E_c [MPa] = k [N/mm] * H [mm] / A [mm^2]
    modulus_mpa = float(slope_n_mm * h_mean_mm / area_mm2)

    # Extract ASTM D695 stress-strain metrics on monotonic strain curve
    clean_ss = (
        df[["Strain_pct", "Stress_MPa"]]
        .groupby("Strain_pct", as_index=False)["Stress_MPa"]
        .mean()
        .sort_values("Strain_pct")
    )
    eps = clean_ss["Strain_pct"].to_numpy() / 100.0
    sig = clean_ss["Stress_MPa"].to_numpy()

    # 0.2% offset yield stress
    eps_0_ref = 0.0 if TOE_COMPENSATION_MODE != "none" else (d_toe / h_mean_mm)
    offset_line = modulus_mpa * (eps - (eps_0_ref + 0.002))
    diff = sig - offset_line
    idx_cross = np.where((eps >= d_join / h_mean_mm) & (diff <= 0))[0]
    if len(idx_cross) > 0 and idx_cross[0] > 0:
        ic = int(idx_cross[0])
        e1, e2, d1, d2 = eps[ic - 1], eps[ic], diff[ic - 1], diff[ic]
        eps_y02 = e1 - d1 * (e2 - e1) / (d2 - d1)
        sig_y02 = float(np.interp(eps_y02, eps, sig))
    else:
        eps_y02, sig_y02 = np.nan, np.nan

    sig_8_mpa = float(np.interp(0.08, eps, sig)) if eps[-1] >= 0.08 else np.nan
    sig_15_mpa = float(np.interp(0.15, eps, sig)) if eps[-1] >= 0.15 else np.nan

    pre_fracture_d = pre_fracture_d_raw - applied_offset
    pre_fracture_strain_pct = (pre_fracture_d / h_mean_mm) * 100.0

    # Strain energy density (area under stress-strain curve) [MJ/m^3 = MPa]
    e_to_15 = np.linspace(0.0, 0.15, 301)
    u_15 = float(_trapz(np.interp(e_to_15, eps, sig), e_to_15)) if eps[-1] >= 0.15 else np.nan
    e_to_frac = np.linspace(0.0, pre_fracture_strain_pct / 100.0, 501)
    u_frac = float(_trapz(np.interp(e_to_frac, eps, sig), e_to_frac))

    meta = {
        "area_mm2": area_mm2,
        "h_mm": h_mean_mm,
        "measured_speed": measured_speed,
        "raw_preload_n": raw_preload_n,
        "stiffness_n_mm": slope_n_mm,
        "toe_offset_mm": applied_offset,
        "lin_window_corr": (d_lin0_raw - applied_offset, d_lin1_raw - applied_offset),
        "pre_fracture_d": pre_fracture_d,
        "pre_fracture_strain_pct": pre_fracture_strain_pct,
        "E_c_MPa": modulus_mpa,
        "Yield_02_MPa": sig_y02,
        "Yield_02_Strain_pct": eps_y02 * 100.0 if not np.isnan(eps_y02) else np.nan,
        "Stress_8pct_MPa": sig_8_mpa,
        "Stress_15pct_MPa": sig_15_mpa,
        "Energy_15pct_MJm3": u_15,
        "Energy_Frac_MJm3": u_frac,
    }
    return df, meta


def resample_xy_to_grid(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_grid: np.ndarray,
    max_x: float | None = None,
) -> np.ndarray:
    """
    Linearly interpolate y_col onto a monotonic x_grid.
    Averages duplicate x readings first; out-of-range values remain NaN.
    """
    sub = df if max_x is None else df[df[x_col] <= max_x]
    ordered = (
        sub[[x_col, y_col]]
        .groupby(x_col, as_index=False)[y_col]
        .mean()
        .sort_values(x_col)
    )
    xp = ordered[x_col].to_numpy()
    fp = ordered[y_col].to_numpy()

    y_interp = np.full_like(x_grid, np.nan, dtype=float)
    valid = (x_grid >= xp[0]) & (x_grid <= xp[-1])
    y_interp[valid] = np.interp(x_grid[valid], xp, fp)
    return y_interp


# =============================================================================
# 3. STATISTICAL P-VALUE ANALYSIS (TWO-TAILED WELCH'S T-TEST)
# =============================================================================
def run_welch_pvalue_analysis(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-tailed Welch's unequal-variance t-test (alpha = 0.05) comparing:
      1. Photoinitiator concentration : HPI (n=6) vs. LPI (n=4)
      2. Illumination intensity       : HPI-HI (n=3) vs. HPI-LI (n=3)

    Why Welch's t-test:
      - Does not assume equal variances (LPI exhibits ~4-5x higher SD than HPI).
      - Handles unequal sample sizes (n=6 vs. n=4) cleanly via Welch-Satterthwaite df.
      - Retains statistical power at n=3 vs. n=3 (unlike Mann-Whitney U, whose
        minimum possible two-sided p-value is 0.10 at n=3 vs. n=3).

    Why HI vs. LI is evaluated within HPI:
      - LPI-LI has n=1 sample (zero variance, cannot be tested against LPI-HI).
      - Naive pooled HI (3 HPI + 3 LPI) vs. LI (3 HPI + 1 LPI) has an unbalanced
        HPI:LPI composition (50:50 vs. 75:25), confounding intensity with PI concentration.
    """
    metrics = [
        ("E_c_MPa", "Apparent Modulus E_c [MPa]"),
        ("Yield_02_MPa", "0.2% Yield Stress [MPa]"),
        ("Stress_8pct_MPa", "Plateau Stress at 8% [MPa]"),
        ("Stress_15pct_MPa", "Stress at 15% (sigma_15) [MPa]"),
        ("Peak_Stress_MPa", "Peak Stress [MPa]"),
        ("Fracture_Strain_pct", "Fracture Onset Strain [%]"),
        ("Energy_15pct_MJm3", "Strain Energy to 15% [MJ/m^3]"),
    ]

    def sig_label(p: float) -> str:
        if np.isnan(p):
            return "N/A"
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"

    rows = []
    for col, label in metrics:
        # 1) HPI (n=6) vs. LPI (n=4)
        hpi = summary_df[summary_df["Group"].str.startswith("HPI")][col].dropna().to_numpy()
        lpi = summary_df[summary_df["Group"].str.startswith("LPI")][col].dropna().to_numpy()
        t_pi, p_pi = stats.ttest_ind(hpi, lpi, equal_var=False)

        # 2) HI vs. LI controlled within HPI: HPI-HI (n=3) vs. HPI-LI (n=3)
        hpi_hi = summary_df[summary_df["Group"] == "HPI-HI"][col].dropna().to_numpy()
        hpi_li = summary_df[summary_df["Group"] == "HPI-LI"][col].dropna().to_numpy()
        t_int, p_int = stats.ttest_ind(hpi_hi, hpi_li, equal_var=False)

        rows.append({
            "Metric": label,
            "HPI_Mean_SD (n=6)": f"{hpi.mean():.2f} ± {hpi.std(ddof=1):.2f}",
            "LPI_Mean_SD (n=4)": f"{lpi.mean():.2f} ± {lpi.std(ddof=1):.2f}",
            "HPI_vs_LPI_t": round(float(t_pi), 3),
            "HPI_vs_LPI_p": round(float(p_pi), 5),
            "PI_Sig": sig_label(float(p_pi)),
            "HPI-HI_Mean_SD (n=3)": f"{hpi_hi.mean():.2f} ± {hpi_hi.std(ddof=1):.2f}",
            "HPI-LI_Mean_SD (n=3)": f"{hpi_li.mean():.2f} ± {hpi_li.std(ddof=1):.2f}",
            "HI_vs_LI_t": round(float(t_int), 3),
            "HI_vs_LI_p": round(float(p_int), 5),
            "Int_Sig": sig_label(float(p_int)),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 4. MAIN PROCESSING PIPELINE
# =============================================================================
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    scale = 1e-3 if PLOT_IN_KN else 1.0
    unit = "kN" if PLOT_IN_KN else "N"
    y_label_fd = f"Force [{unit}]"
    x_label_fd = (
        "Toe-Compensated Displacement [mm]"
        if TOE_COMPENSATION_MODE != "none"
        else "Displacement [mm]"
    )
    y_label_ss = "Engineering Stress [MPa]"
    x_label_ss = (
        "Toe-Compensated Engineering Strain [%]"
        if TOE_COMPENSATION_MODE != "none"
        else "Engineering Strain [%]"
    )

    # --- Step A: Load, clean, toe-compensate & normalize all 10 .dat files ---
    raw_data = {}
    pre_frac_d_limits = {}
    pre_frac_eps_limits = {}
    summary_rows = []

    global_max_d = 0.0
    global_max_f = 0.0
    global_max_eps = 0.0
    global_max_sig = 0.0

    for group_name, sample_entries in GROUPS.items():
        raw_data[group_name] = {}
        pre_frac_d_limits[group_name] = {}
        pre_frac_eps_limits[group_name] = {}

        d_mean_mm = GROUP_GEOMETRY[group_name]["D_mm"]
        h_mean_mm = GROUP_GEOMETRY[group_name]["H_mm"]

        for sample_name, fname in sample_entries:
            fpath = DATA_DIR / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Could not find {fpath.resolve()}")

            df, meta = load_mts_dat(fpath, d_mean_mm=d_mean_mm, h_mean_mm=h_mean_mm)
            raw_data[group_name][sample_name] = df
            pre_frac_d_limits[group_name][sample_name] = meta["pre_fracture_d"]
            pre_frac_eps_limits[group_name][sample_name] = meta["pre_fracture_strain_pct"]

            idx_peak = int(df["Force_N"].idxmax())
            d_lin0, d_lin1 = meta["lin_window_corr"]

            summary_rows.append({
                "Group": group_name,
                "Sample": sample_name,
                "Outcome": SAMPLE_META[sample_name]["outcome"],
                "Mean_D_mm": round(d_mean_mm, 3),
                "Mean_H_mm": round(h_mean_mm, 2),
                "Mean_Area_mm2": round(meta["area_mm2"], 2),
                "Speed_mm_per_min": round(meta["measured_speed"], 3),
                f"Preload_{unit}": round(meta["raw_preload_n"] * scale, 2),
                "Toe_Offset_mm": round(meta["toe_offset_mm"], 3),
                f"Peak_Force_{unit}": round(df["Force_N"].iloc[idx_peak] * scale, 2),
                "Disp_at_Peak_mm": round(df["Disp_mm"].iloc[idx_peak], 3),
                "End_Disp_mm": round(df["Disp_mm"].iloc[-1], 3),
                "Stiffness_kN_per_mm": round(meta["stiffness_n_mm"] / 1000.0, 2),
                "Linear_Window_mm": f"{d_lin0:.2f}-{d_lin1:.2f}",
                "E_c_MPa": round(meta["E_c_MPa"], 1),
                "Yield_02_MPa": round(meta["Yield_02_MPa"], 2),
                "Stress_8pct_MPa": round(meta["Stress_8pct_MPa"], 2),
                "Stress_15pct_MPa": round(meta["Stress_15pct_MPa"], 2),
                "Peak_Stress_MPa": round(float(df["Stress_MPa"].iloc[idx_peak]), 2),
                "Strain_at_Peak_pct": round(float(df["Strain_pct"].iloc[idx_peak]), 2),
                "Fracture_Strain_pct": round(meta["pre_fracture_strain_pct"], 2),
                "Energy_15pct_MJm3": round(meta["Energy_15pct_MJm3"], 2),
                "Energy_Frac_MJm3": round(meta["Energy_Frac_MJm3"], 2),
            })

            global_max_d = max(global_max_d, float(df["Disp_mm"].max()))
            global_max_f = max(global_max_f, float(df["Force_N"].max() * scale))
            global_max_eps = max(global_max_eps, float(df["Strain_pct"].max()))
            global_max_sig = max(global_max_sig, float(df["Stress_MPa"].max()))

    summary_df = pd.DataFrame(summary_rows)
    pval_df = run_welch_pvalue_analysis(summary_df)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    print(f"\n=== Sample Summary (610 N Tare | Toe Mode: {TOE_COMPENSATION_MODE}) ===")
    print(
        summary_df[
            [
                "Group",
                "Sample",
                "Toe_Offset_mm",
                "E_c_MPa",
                "Yield_02_MPa",
                "Stress_8pct_MPa",
                "Stress_15pct_MPa",
                "Peak_Stress_MPa",
                "Fracture_Strain_pct",
                "Energy_15pct_MJm3",
            ]
        ].to_string(index=False)
    )

    print("\n=== Welch's Two-Sample t-Test: HPI (n=6) vs. LPI (n=4) [alpha = 0.05] ===")
    print(
        pval_df[
            [
                "Metric",
                "HPI_Mean_SD (n=6)",
                "LPI_Mean_SD (n=4)",
                "HPI_vs_LPI_t",
                "HPI_vs_LPI_p",
                "PI_Sig",
            ]
        ].to_string(index=False)
    )

    print("\n=== Welch's Two-Sample t-Test: HI vs. LI within HPI [HPI-HI (n=3) vs. HPI-LI (n=3)] ===")
    print(
        pval_df[
            [
                "Metric",
                "HPI-HI_Mean_SD (n=3)",
                "HPI-LI_Mean_SD (n=3)",
                "HI_vs_LI_t",
                "HI_vs_LI_p",
                "Int_Sig",
            ]
        ].to_string(index=False)
    )
    print("Note: LPI-HI (n=3) vs. LPI-LI (n=1) cannot be tested (n=1 has zero variance).")

    # --- Step B: Interpolate onto common Displacement and Strain grids ---
    d_global = np.round(np.arange(0.0, global_max_d + GRID_STEP_MM, GRID_STEP_MM), 4)
    eps_global = np.round(
        np.arange(0.0, global_max_eps + STRAIN_GRID_STEP_PCT, STRAIN_GRID_STEP_PCT), 4
    )

    avg_fd_table = pd.DataFrame({"Disp_mm": d_global})
    avg_ss_table = pd.DataFrame({"Strain_pct": eps_global})

    for group_name, samples in raw_data.items():
        sample_cols = []
        avg_fd_glob_tmp = pd.DataFrame({"Disp_mm": d_global})
        avg_ss_glob_tmp = pd.DataFrame({"Strain_pct": eps_global})

        for sample_name, df in samples.items():
            sample_cols.append(sample_name)

            d_cap = pre_frac_d_limits[group_name][sample_name] if STOP_AVG_BEFORE_FRACTURE else None
            avg_fd_glob_tmp[sample_name] = (
                resample_xy_to_grid(df, "Disp_mm", "Force_N", d_global, max_x=d_cap) * scale
            )

            eps_cap = (
                pre_frac_eps_limits[group_name][sample_name] if STOP_AVG_BEFORE_FRACTURE else None
            )
            avg_ss_glob_tmp[sample_name] = resample_xy_to_grid(
                df, "Strain_pct", "Stress_MPa", eps_global, max_x=eps_cap
            )

        n_samples = len(sample_cols)

        valid_fd = avg_fd_glob_tmp[sample_cols].notna().all(axis=1)
        avg_fd_table[f"{group_name}_Mean_{unit}"] = np.where(
            valid_fd, avg_fd_glob_tmp[sample_cols].mean(axis=1), np.nan
        )
        if n_samples > 1:
            avg_fd_table[f"{group_name}_SD_{unit}"] = np.where(
                valid_fd, avg_fd_glob_tmp[sample_cols].std(axis=1, ddof=1), np.nan
            )

        valid_ss = avg_ss_glob_tmp[sample_cols].notna().all(axis=1)
        avg_ss_table[f"{group_name}_Mean_MPa"] = np.where(
            valid_ss, avg_ss_glob_tmp[sample_cols].mean(axis=1), np.nan
        )
        if n_samples > 1:
            avg_ss_table[f"{group_name}_SD_MPa"] = np.where(
                valid_ss, avg_ss_glob_tmp[sample_cols].std(axis=1, ddof=1), np.nan
            )

    # Consistent axes across all Force-Displacement diagrams
    x_lim_fd = float(np.ceil(global_max_d * 2.0) / 2.0)
    y_step_fd = 1.0 if PLOT_IN_KN else 1000.0
    y_lim_fd = float(np.ceil(global_max_f / y_step_fd) * y_step_fd)

    # Consistent axes across all Engineering Stress-Strain diagrams
    x_lim_ss = float(np.ceil(global_max_eps / 2.0) * 2.0)
    y_lim_ss = float(np.ceil(global_max_sig / 10.0) * 10.0)

    # --- Step C: Generate all 10 Matplotlib figures (5 Force-Disp + 5 Stress-Strain) ---
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "legend.fontsize": 9.5,
    })

    # 1) Diagrams 1-4: Force vs. Displacement (individual samples per group, no title)
    for idx, (group_name, samples) in enumerate(raw_data.items(), start=1):
        fig, ax = plt.subplots(figsize=(7.4, 4.9))
        colors = GROUP_COLORS[group_name]

        for s_idx, (sample_name, df) in enumerate(samples.items()):
            color = colors[s_idx % len(colors)]
            outcome = SAMPLE_META[sample_name]["outcome"]
            cat = SAMPLE_META[sample_name]["category"]
            label = f"{sample_name} — {outcome}"

            ax.plot(df["Disp_mm"], df["Force_N"] * scale, color=color, linewidth=1.6, label=label)

            if ANNOTATE_ENDPOINTS:
                ax.scatter(
                    df["Disp_mm"].iloc[-1],
                    df["Force_N"].iloc[-1] * scale,
                    color=color,
                    marker=ENDPOINT_MARKERS[cat],
                    s=55,
                    zorder=5,
                    edgecolors="white",
                    linewidths=0.6,
                )

        ax.set_xlabel(x_label_fd)
        ax.set_ylabel(y_label_fd)
        ax.set_xlim(0, x_lim_fd)
        ax.set_ylim(0, y_lim_fd)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True, loc="upper left")
        fig.tight_layout()

        fig.savefig(FIG_DIR / f"Diagram_{idx}_{group_name}.png", dpi=300)
        fig.savefig(FIG_DIR / f"Diagram_{idx}_{group_name}.pdf")
        plt.close(fig)

    # 2) Diagram 5: Force vs. Displacement Group Averages (no title)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for group_name, sample_entries in GROUPS.items():
        x = avg_fd_table["Disp_mm"]
        y_mean = avg_fd_table[f"{group_name}_Mean_{unit}"]
        color = AVG_COLORS[group_name]

        if len(sample_entries) > 1:
            label = (
                f"{group_name} (mean ± 1 SD, n={len(sample_entries)})"
                if SHOW_SD_BANDS
                else f"{group_name} (mean, n={len(sample_entries)})"
            )
        else:
            label = f"{group_name} (single sample, n=1)"

        ax.plot(x, y_mean, color=color, linewidth=2.0, label=label)
        if SHOW_SD_BANDS and len(sample_entries) > 1:
            y_sd = avg_fd_table[f"{group_name}_SD_{unit}"]
            ax.fill_between(
                x, (y_mean - y_sd).clip(lower=0), y_mean + y_sd, color=color, alpha=0.15
            )

    ax.set_xlabel(x_label_fd)
    ax.set_ylabel(y_label_fd)
    ax.set_xlim(0, x_lim_fd)
    ax.set_ylim(0, y_lim_fd)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Diagram_5_Group_Averages.png", dpi=300)
    fig.savefig(FIG_DIR / "Diagram_5_Group_Averages.pdf")
    plt.close(fig)

    # 3) Stress-Strain Diagrams 1-4: Engineering Stress vs. Engineering Strain (no title)
    for idx, (group_name, samples) in enumerate(raw_data.items(), start=1):
        fig, ax = plt.subplots(figsize=(7.4, 4.9))
        colors = GROUP_COLORS[group_name]

        for s_idx, (sample_name, df) in enumerate(samples.items()):
            color = colors[s_idx % len(colors)]
            outcome = SAMPLE_META[sample_name]["outcome"]
            cat = SAMPLE_META[sample_name]["category"]
            label = f"{sample_name} — {outcome}"

            ax.plot(df["Strain_pct"], df["Stress_MPa"], color=color, linewidth=1.6, label=label)

            if ANNOTATE_ENDPOINTS:
                ax.scatter(
                    df["Strain_pct"].iloc[-1],
                    df["Stress_MPa"].iloc[-1],
                    color=color,
                    marker=ENDPOINT_MARKERS[cat],
                    s=55,
                    zorder=5,
                    edgecolors="white",
                    linewidths=0.6,
                )

        if SHOW_STRAIN_15_GUIDE:
            ax.axvline(15.0, color="gray", linestyle=":", linewidth=1.1, alpha=0.75)

        ax.set_xlabel(x_label_ss)
        ax.set_ylabel(y_label_ss)
        ax.set_xlim(0, x_lim_ss)
        ax.set_ylim(0, y_lim_ss)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True, loc="upper left")
        fig.tight_layout()

        fig.savefig(FIG_DIR / f"StressStrain_{idx}_{group_name}.png", dpi=300)
        fig.savefig(FIG_DIR / f"StressStrain_{idx}_{group_name}.pdf")
        plt.close(fig)

    # 4) Stress-Strain Diagram 5: Engineering Stress vs. Engineering Strain Group Averages (no title)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for group_name, sample_entries in GROUPS.items():
        x = avg_ss_table["Strain_pct"]
        y_mean = avg_ss_table[f"{group_name}_Mean_MPa"]
        color = AVG_COLORS[group_name]

        if len(sample_entries) > 1:
            label = (
                f"{group_name} (mean ± 1 SD, n={len(sample_entries)})"
                if SHOW_SD_BANDS
                else f"{group_name} (mean, n={len(sample_entries)})"
            )
        else:
            label = f"{group_name} (single sample, n=1)"

        ax.plot(x, y_mean, color=color, linewidth=2.0, label=label)
        if SHOW_SD_BANDS and len(sample_entries) > 1:
            y_sd = avg_ss_table[f"{group_name}_SD_MPa"]
            ax.fill_between(
                x, (y_mean - y_sd).clip(lower=0), y_mean + y_sd, color=color, alpha=0.15
            )

    if SHOW_STRAIN_15_GUIDE:
        ax.axvline(15.0, color="gray", linestyle=":", linewidth=1.1, alpha=0.75)
        ax.text(15.3, 6.0, r"$\varepsilon = 15\%$ ($\sigma_{15}$)", color="gray", fontsize=9.5)

    ax.set_xlabel(x_label_ss)
    ax.set_ylabel(y_label_ss)
    ax.set_xlim(0, x_lim_ss)
    ax.set_ylim(0, y_lim_ss)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "StressStrain_5_Group_Averages.png", dpi=300)
    fig.savefig(FIG_DIR / "StressStrain_5_Group_Averages.pdf")
    plt.close(fig)

    print(f"\nDone! Saved 20 figure files (10 PNG + 10 PDF) to: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()