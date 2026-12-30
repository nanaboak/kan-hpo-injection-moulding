"""
===============================================================================
 TUNING KOLMOGOROV-ARNOLD NETWORKS  ·  ONE SCRIPT, FULL PIPELINE  (v6)
===============================================================================
Author : Prince Nana Boakye

QUESTION
  Does the choice of the tuner (grid search, PSO, GWO, SKF, Bayesian
  optimisation) matter for a KAN that predicts the quality of injection moulded
  gears, when every tuner has the same budget, and does an advantage survive
  fine-tuning on other moulds?


STAGES  (python KAN_HPO.py runs all of them, resumable)
  data      sizes of all datasets
  tune      mould A: signal selection, nested shot-grouped 4 x 4-fold CV,
            54 evaluations per tuner, three search seeds (grid: one run),
            every incumbent retrained with ten network seeds; deployment tuning
            on all of mould A
  timing    clean tuning times, three repetitions per tuner
  finetune  moulds B, C, D: first 60 % of the shots in time labelled, last 40 %
            tested; L2-SP fine-tuning and training from scratch
  summary   statistics, tables, figures, report

USAGE
  python KAN_HPO.py --quick                      # smoke test before the full run
  python KAN_HPO.py                              # full study
  python KAN_HPO.py --jobs 6                     # number of parallel jobs
  python KAN_HPO.py --stage summary              # tables and figures only
  Interrupted?  Run the same command again: finished jobs are skipped.
===============================================================================
"""
import os
import sys
import copy
import glob
import json
import time
import pickle
import logging
import inspect
import argparse
import itertools
import traceback
import warnings
from collections import Counter
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

# Some cluster Pythons are built without sqlite3, which Optuna needs on import.
try:
    import sqlite3  # noqa: F401
except ImportError:
    try:
        import pysqlite3 as _pysqlite3
        sys.modules["sqlite3"] = _pysqlite3
        sys.modules["sqlite3.dbapi2"] = _pysqlite3.dbapi2
    except ImportError:
        pass

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import rankdata

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

STUDY_VERSION = "v6"
REVISION = 2                    # 2: BO uses the same range of the grid update epoch as the other tuners
RANDOM_STATE = 42               # folds, signal selection and the networks of the search
CAVITY_NUMBERS = [1, 2, 3, 4]

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CHAR_META = {
    "MDK": dict(label="Gear diameter", unit="mm", report_unit="µm", scale=1000.0,
                lsl=90.861, usl=91.059),
    "Tensile": dict(label="Tensile force", unit="N", report_unit="N", scale=1.0,
                    lsl=13000.0, usl=None),
    "Viscosity": dict(label="Viscosity", unit="cm³/g", report_unit="cm³/g", scale=1.0,
                      lsl=250.0, usl=None),
}
CHARACTERISTICS = list(CHAR_META)
SOURCE_MOULD = "A"
TARGET_MOULDS = ["B", "C", "D"]

FILE_PATTERNS = {
    "A": ["{c}_TrainingData.csv", "Mold A_{c}_TrainingData.csv", "Mold_A_{c}_TrainingData.csv"],
    "B": ["Mold_B_{c}_TrainingData.csv", "Mold B_{c}_TrainingData.csv"],
    "C": ["Mold_C_{c}_TrainingData.csv", "Mold C_{c}_TrainingData.csv"],
    "D": ["Mold_D_{c}_TrainingData.csv", "Mold D_{c}_TrainingData.csv"],
}

SHOT_KEY = "ID_Zk"
CAVITY_COL = "CavityNumber"

RAW_PROCESS_FEATURES = [
    "ActTimCycle", "ActTimInjection", "ActTimPlastification",
    "ActVolMaterialCushion", "ActVolSwitchOver", "ActVolPstDecompression",
    "ActPrsSwitchOver", "ActPrsInjectionMax", "ActVolPlasticization",
    "ActTmpFeedZone", "ActTmpNozzleZone", "ActTmpBarrelZone2",
    "ActTmpBarrelZone3", "ActTmpBarrelZone4", "ActTmpBarrelZone5",
    "ActTmpMoldZone1", "ActTmpMoldZone2",
    "ActTmpCoolingUnit1", "ActFlwCoolingUnit1", "ActTmpCoolingUnit2",
    "ActFlwCoolingUnit2", "ActTmpCoolingUnit3", "ActFlwCoolingUnit3",
    "ActTmpCoolingUnit5", "ActFlwCoolingUnit5", "ActTmpCoolingUnit6",
    "ActFlwCoolingUnit6", "ActTmpCoolingUnit7", "ActFlwCoolingUnit7",
]
MAX_COLS = [f"ActPrsCavity{n}Max" for n in CAVITY_NUMBERS]
SW_COLS = [f"ActPrsCavity{n}SwitchOver" for n in CAVITY_NUMBERS]
ENGINEERED = {"CavityUniqueSwitchOver": SW_COLS, "CavityUniqueMax": MAX_COLS}
CANDIDATE_FEATURES = RAW_PROCESS_FEATURES + list(ENGINEERED)       # 31
OWN_CAVITY_FEATURES = list(ENGINEERED)
ONEHOT_COLS = [f"Cavity_{c}" for c in CAVITY_NUMBERS]
_COOL_UNITS = [1, 2, 3, 5, 6, 7]

NORMALITY_ALPHA = 0.05
MAD_THRESHOLD = 3.5
MAD_CONST = 0.6745

# Signal selection (the importance stage uses the KAN)
CV_VARIANCE_THRESHOLD = 0.01
PEARSON_CORR_THRESHOLD = 0.90
PERMUTATION_N_REPEATS = 30
FS_CV_FOLDS = 4
ALWAYS_KEEP_CAVITY_FEATURES = True

# ── Tuners ──────────────────────────────────────────────────────────────────
TUNERS = ["grid", "pso", "gwo", "skf", "bo"]
TUNER_LABEL = {"grid": "Grid", "pso": "PSO", "gwo": "GWO", "skf": "SKF", "bo": "BO"}
STOCHASTIC_TUNERS = {"pso", "gwo", "skf", "bo"}

# ── Study settings ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "Data")
OUT_DIR = os.path.join(SCRIPT_DIR, f"Results_{STUDY_VERSION}")
OUTER_FOLDS = 4                 # outer shot-grouped CV on mould A
INNER_FOLDS = 4                 # inner shot-grouped CV used by every tuner
N_SEEDS = 3                     # search seeds of the stochastic tuners (grid runs once)
N_NET_SEEDS = 10                # network seeds 1..10 of every reported setting
VAL_SHOT_FRACTION = 0.20        # share of the training SHOTS used for early stopping
MIN_VAL_SHOTS = 2
ANYTIME_BUDGETS = [6, 12, 18, 27, 36, 54]
GRID_ORDER_SEED = 0             # fixed random visiting order of the grid (only the
                                # curve over the evaluations depends on it)
TIMING_REPEATS = 3              # clean timing: search seeds 0, 1, 2 (grid: three repetitions)
LABEL_FRACTION = 0.60           # fine-tuning: first 60 % of the target shots are labelled
FT_LAMBDAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]        # weights of the L2-SP penalty
FT_EPOCHS = 150
FT_LR = 1e-3
FT_INNER_FOLDS = 3
ALPHA = 0.05
QUICK = False
THREADS = 1


def net_seeds():
    """Network seeds of the reported networks; 42 (search) is never among them."""
    return list(range(1, N_NET_SEEDS + 1))


def set_quick():
    """Smoke test: small grid, short training, few repeats.  Not for results."""
    global QUICK, PERMUTATION_N_REPEATS, INNER_FOLDS, N_SEEDS, ANYTIME_BUDGETS
    global FT_EPOCHS, FT_LAMBDAS, N_NET_SEEDS, TIMING_REPEATS
    QUICK = True
    PERMUTATION_N_REPEATS, INNER_FOLDS, N_SEEDS = 3, 2, 2
    ANYTIME_BUDGETS = [2, 4, 8]
    FT_EPOCHS, FT_LAMBDAS = 20, [1.0, 100.0]
    N_NET_SEEDS, TIMING_REPEATS = 3, 2


# =============================================================================
# LOGGING
# =============================================================================
def get_logger(log_path):
    logger = logging.getLogger("Script")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    return logger


def environment_info():
    import platform
    import scipy
    import sklearn
    info = dict(python=platform.python_version(), device="cpu", threads_per_training=THREADS,
                cpu_count=os.cpu_count(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    try:
        import optuna
        info["optuna"] = optuna.__version__
    except ImportError as exc:
        info["optuna"] = f"import failed: {exc}"
    return info


# =============================================================================
# 2. DATA LOADING AND FEATURE ENGINEERING
# =============================================================================
def find_data_file(data_dir, mould, characteristic):
    for pat in FILE_PATTERNS[mould]:
        p = os.path.join(data_dir, pat.format(c=characteristic))
        if os.path.exists(p):
            return p
    return None


def load_mould_data(data_dir, mould, characteristic):
    path = find_data_file(data_dir, mould, characteristic)
    if path is None:
        raise FileNotFoundError(f"No data file for mould {mould}, {characteristic} in {data_dir}")
    df = pd.read_csv(path)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df[CAVITY_COL] = pd.to_numeric(df[CAVITY_COL], errors="coerce")
    df = df.dropna(subset=["Value", CAVITY_COL, SHOT_KEY]).reset_index(drop=True)
    df[CAVITY_COL] = df[CAVITY_COL].astype(int)
    return df, path


SCREEN_TEMP_MAX = 500.0
SCREEN_CAVITY_RATIO = 0.5


def screen_sensors(work):
    """Sensor plausibility screen (inputs only, identical per mould):
    swapped coolant channels are swapped back, temperature place-holders
    (> 500 degC) become missing, and a failed cavity pressure sensor (peak below
    half of the median of the other three cavities) is set to missing."""
    log = {}
    for u in _COOL_UNITS:
        tc, fc = f"ActTmpCoolingUnit{u}", f"ActFlwCoolingUnit{u}"
        t, f = work[tc].values.astype(float), work[fc].values.astype(float)
        m = np.isfinite(t) & np.isfinite(f) & (t < f)
        if m.any():
            work.loc[m, tc], work.loc[m, fc] = f[m], t[m]
            log[f"cooling_unit{u}_swapped"] = int(m.sum())
    for c in RAW_PROCESS_FEATURES:
        if c.startswith("ActTmp") and not c.startswith("ActTmpCooling"):
            m = work[c].values.astype(float) > SCREEN_TEMP_MAX
            if m.any():
                work.loc[m, c] = np.nan
                log[f"{c}_placeholder"] = int(m.sum())
    P = work[MAX_COLS].values.astype(float)
    failed = np.zeros_like(P, bool)
    for k in range(P.shape[1]):
        ref = np.nanmedian(np.delete(P, k, axis=1), axis=1)
        failed[:, k] = np.isfinite(ref) & (P[:, k] < SCREEN_CAVITY_RATIO * ref)
    for k, (mc, sc) in enumerate(zip(MAX_COLS, SW_COLS)):
        work.loc[failed[:, k], [mc, sc]] = np.nan
        if failed[:, k].any():
            log[f"cavity{k + 1}_sensor_failed"] = int(failed[:, k].sum())
    return work, log


def engineer_features(df):
    """Own-cavity pressures and the one-hot cavity label.

    Returns a tidy frame with __shot, __cav, __y, __time, the 31 raw
    candidates and the four one-hot cavity columns, plus the number of parts
    dropped for missing process values."""
    work = df.copy()
    for c in RAW_PROCESS_FEATURES + MAX_COLS + SW_COLS:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work, _ = screen_sensors(work)
    idx = (work[CAVITY_COL].astype(int) - 1).clip(0, len(CAVITY_NUMBERS) - 1).values
    rows = np.arange(len(work))
    for name, src in ENGINEERED.items():
        work[name] = work[src].values[rows, idx]
    for c in CAVITY_NUMBERS:
        work[f"Cavity_{c}"] = (work[CAVITY_COL] == c).astype(float)
    out = pd.DataFrame({"__shot": work[SHOT_KEY].astype(str).values,
                        "__cav": work[CAVITY_COL].values,
                        "__y": work["Value"].values})
    if "DateTime_Zk" in work.columns:
        t = pd.to_datetime(work["DateTime_Zk"], errors="coerce")
        out["__time"] = t.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").values
    else:
        out["__time"] = ""
    for c in CANDIDATE_FEATURES + ONEHOT_COLS:
        out[c] = work[c].values
    n0 = len(out)
    out = out.dropna(subset=[c for c in out.columns if c != "__time"]).reset_index(drop=True)
    return out, n0 - len(out)


def shots_in_time_order(frame):
    """Shot keys sorted by their first time stamp (stable on ties)."""
    t = pd.to_datetime(frame["__time"], errors="coerce")
    return (frame.assign(_t=t).groupby("__shot")["_t"].min()
            .sort_values(kind="mergesort").index.values)


def design_matrix(frame, features):
    cols = list(features) + list(ONEHOT_COLS)
    return frame[cols].values.astype(float), cols


# =============================================================================
# 3. TARGET PREPROCESSING  (Shapiro gate -> Box-Cox -> per-cavity MAD)
# =============================================================================
def _fmt_p(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def shapiro_test(y, seed=RANDOM_STATE):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    sub = y if len(y) <= 5000 else np.random.RandomState(seed).choice(y, 5000, False)
    w, p = sp_stats.shapiro(sub)
    return float(w), float(p), int(len(sub))


def preprocess_target(frame, logger=None, tag=""):
    """Box-Cox transformation only when the Shapiro-Wilk test rejects normality.  Rows with
    |modified z| > 3.5 within their cavity are removed; models are always
    trained and evaluated on the original scale."""
    y = frame["__y"].values.astype(float)
    cav = frame["__cav"].values
    w, p, n_sw = shapiro_test(y)
    info = dict(n_before=int(len(y)), shapiro_W=w, shapiro_p=p, shapiro_n=n_sw)
    if p < NORMALITY_ALPHA:
        shift = 1.0 - float(np.min(y))
        y_t, lam = sp_stats.boxcox(y + shift)
        info.update(transform="boxcox", boxcox_lambda=float(lam), boxcox_shift=shift)
    else:
        y_t = y.copy()
        info.update(transform="identity", boxcox_lambda=None, boxcox_shift=0.0)
    z = np.full(len(y_t), np.nan)
    for c in np.unique(cav):
        m = cav == c
        med = float(np.median(y_t[m]))
        mad = float(np.median(np.abs(y_t[m] - med)))
        if mad <= 0:
            sd = float(np.std(y_t[m], ddof=1))
            mad = MAD_CONST * sd if sd > 0 else 1e-12
        z[m] = MAD_CONST * (y_t[m] - med) / mad
    flag = np.abs(z) > MAD_THRESHOLD
    clean = frame.loc[~flag].reset_index(drop=True)
    info.update(n_removed=int(flag.sum()), pct_removed=float(100.0 * flag.mean()),
                n_after=int(len(clean)), n_shots_after=int(clean["__shot"].nunique()))
    if logger:
        tr = (f"Box-Cox (lambda={info['boxcox_lambda']:.3f})"
              if info["transform"] == "boxcox" else "no transformation")
        logger.info(f"    {tag} Shapiro-Wilk W={w:.4f} p={_fmt_p(p)} -> {tr}; "
                    f"MAD |z|>{MAD_THRESHOLD} removed {info['n_removed']} of "
                    f"{info['n_before']} ({info['pct_removed']:.2f} %), "
                    f"{info['n_shots_after']} shots")
    return clean, info


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    return float(np.sqrt(np.mean((y[ok] - p[ok]) ** 2)))


# =============================================================================
# 4. KOLMOGOROV-ARNOLD NETWORK
# =============================================================================
class _KANLayer(nn.Module):
    """KAN layer with cubic B-splines and a SiLU residual on every connection
    (Liu et al. 2025).  One grid per layer, starting on [lo, hi]."""

    def __init__(self, n_in, n_out, G=5, k=3, lo=-1.0, hi=1.0):
        super().__init__()
        self.n_in, self.n_out, self.G, self.k = n_in, n_out, G, k
        self.coef = nn.Parameter(torch.randn(n_in, n_out, G + k) * 0.1)
        self.residual_scale = nn.Parameter(torch.ones(n_in, n_out) * 0.1)
        self.register_buffer("grid", self._extended_grid(lo, hi))

    def _extended_grid(self, lo, hi):
        h = (hi - lo) / self.G
        return lo + h * torch.arange(-self.k, self.G + self.k + 1, dtype=torch.float32)

    def _b_spline_basis(self, x):
        x = x.clamp(self.grid[self.k].item(), self.grid[-(self.k + 1)].item())
        x_e = x.unsqueeze(-1)
        grid_e = self.grid.view(1, 1, -1)
        B = ((x_e >= grid_e[..., :-1]) & (x_e < grid_e[..., 1:])).float()
        for d in range(1, self.k + 1):
            g0, g1 = self.grid[:-(d + 1)], self.grid[d:-1]
            g2, g3 = self.grid[1:-d], self.grid[d + 1:]
            w1 = (x_e - g0.view(1, 1, -1)) / (g1 - g0).clamp(min=1e-8).view(1, 1, -1)
            w2 = (g3.view(1, 1, -1) - x_e) / (g3 - g2).clamp(min=1e-8).view(1, 1, -1)
            B = w1 * B[..., :-1] + w2 * B[..., 1:]
        return B

    def forward(self, x):
        spline = torch.einsum("bin,ion->bo", self._b_spline_basis(x), self.coef)
        residual = torch.einsum("bi,io->bo", torch.nn.functional.silu(x), self.residual_scale)
        return spline + residual

    @torch.no_grad()
    def update_grid(self, x, margin=0.01):
        """Place the grid over the observed input range and refit the spline
        coefficients by least squares, so that every learned curve is kept.
        A very small ridge towards the old coefficients fixes the coefficients
        of intervals without data."""
        old = torch.einsum("bin,ion->bio", self._b_spline_basis(x), self.coef).double()
        lo, hi = x.min().item(), x.max().item()
        m = margin * max(hi - lo, 1e-6)
        self.grid.copy_(self._extended_grid(lo - m, hi + m))
        A = self._b_spline_basis(x).double().permute(1, 0, 2)            # input x part x basis
        Y = old.permute(1, 0, 2)                                         # input x part x output
        C = self.coef.double().permute(0, 2, 1)                          # input x basis x output
        ridge = 1e-6 * len(x)
        lhs = A.transpose(1, 2) @ A + ridge * torch.eye(A.shape[2], dtype=torch.float64)
        self.coef.copy_(torch.linalg.solve(lhs, A.transpose(1, 2) @ Y + ridge * C)
                        .permute(0, 2, 1).float())


class _KANNet(nn.Module):
    def __init__(self, width, G=5, k=3):
        super().__init__()
        # inputs are scaled to 0-1, hidden values lie around zero
        self.layers = nn.ModuleList([
            _KANLayer(width[i], width[i + 1], G=G, k=k, lo=0.0 if i == 0 else -1.0, hi=1.0)
            for i in range(len(width) - 1)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x.squeeze(-1)

    @torch.no_grad()
    def update_all_grids(self, x):
        for layer in self.layers:
            layer.update_grid(x)
            x = layer(x)


def early_stopping_split(groups, seed):
    """Shot-level split for early stopping: VAL_SHOT_FRACTION of the shots, with
    all their parts, are set aside.  Returns training and validation indices."""
    groups = np.asarray(groups)
    shots = np.unique(groups)
    if len(shots) < 2 * MIN_VAL_SHOTS:
        raise ValueError(f"too few shots for early stopping ({len(shots)})")
    n_val = max(MIN_VAL_SHOTS, int(round(VAL_SHOT_FRACTION * len(shots))))
    val = np.random.RandomState(seed).permutation(shots)[:n_val]
    is_val = np.isin(groups, val)
    return np.where(~is_val)[0], np.where(is_val)[0]


class KANRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, hidden_dims=(16, 8), n_grid=5, k=3, lr=5e-3, max_iter=200,
                 batch_size=32, weight_decay=1e-4, patience=20,
                 grid_update_epoch=20, random_state=RANDOM_STATE):
        self.hidden_dims = hidden_dims
        self.n_grid = n_grid
        self.k = k
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.patience = patience
        self.grid_update_epoch = grid_update_epoch
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        if groups is None:
            raise ValueError("shot labels are required: early stopping is split by shot")
        torch.manual_seed(self.random_state)
        X_t = torch.tensor(np.asarray(X, dtype=np.float32))
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))
        n_features = X_t.shape[1]
        net = _KANNet([n_features] + list(self.hidden_dims) + [1], G=int(self.n_grid), k=int(self.k))
        opt = optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_iter, eta_min=self.lr * 1e-3)
        loss_fn = nn.MSELoss()
        tr, va = early_stopping_split(groups, self.random_state)
        X_tr, y_tr, X_va, y_va = X_t[tr], y_t[tr], X_t[va], y_t[va]
        best, no_improve, state = float("inf"), 0, None
        self.grid_updated_, self.best_epoch_, self.epochs_run_ = False, 0, 0
        for epoch in range(1, self.max_iter + 1):
            net.train()
            perm = torch.randperm(len(X_tr))
            for s in range(0, len(X_tr), self.batch_size):
                b = perm[s:s + self.batch_size]
                opt.zero_grad()
                loss_fn(net(X_tr[b]), y_tr[b]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                opt.step()
            sched.step()
            if epoch == self.grid_update_epoch:
                net.update_all_grids(X_tr)
                for layer in net.layers:            # moments of the old coefficients
                    opt.state.pop(layer.coef, None)
                self.grid_updated_ = True
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(X_va), y_va).item()
            self.epochs_run_ = epoch
            if val < best - 1e-9:
                best, no_improve, self.best_epoch_ = val, 0, epoch
                state = copy.deepcopy(net.state_dict())
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break
        if state is not None:
            net.load_state_dict(state)
        self.net_ = net.eval()
        self.n_features_in_ = n_features
        self.is_fitted_ = True
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy().ravel()
        if not np.all(np.isfinite(out)):
            good = out[np.isfinite(out)]
            out = np.where(np.isfinite(out), out, float(good.mean()) if len(good) else 0.0)
        return out

    def n_parameters(self):
        return int(sum(p.numel() for p in self.net_.parameters()))


# Settings that are not tuned, equal for every tuner
KAN_FIXED = dict(k=3, max_iter=200, batch_size=32, patience=20)
# Fixed setting of the signal selection
KAN_BASELINE = dict(hidden_dims=(16, 8), n_grid=5, lr=5e-3, weight_decay=1e-4, grid_update_epoch=20)


def build_kan(params=None, seed=RANDOM_STATE):
    """KAN with inputs and target scaled to 0-1 (fitted on the training parts only)."""
    p = dict(KAN_BASELINE, **KAN_FIXED)
    if QUICK:
        p["max_iter"] = 15
    p.update(params or {})
    p["random_state"] = int(seed)
    pipe = Pipeline([("scaler", MinMaxScaler()), ("model", KANRegressor(**p))])
    return TransformedTargetRegressor(regressor=pipe, transformer=MinMaxScaler())


def fit_kan(params, X, y, shots, seed=RANDOM_STATE):
    return build_kan(params, seed).fit(X, y, model__groups=np.asarray(shots))


def unwrap(est):
    pipe = est.regressor_
    return pipe.named_steps["scaler"], pipe.named_steps["model"]


def fit_networks(params, X, y, shots):
    """The same setting trained with every network seed."""
    return [fit_kan(params, X, y, shots, seed=s) for s in net_seeds()]


def grouped_splits(groups, n_splits=4, n_repeats=1, seed=RANDOM_STATE):
    """Shot-grouped K-fold: every part of a shot falls into the same fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_all = np.arange(len(groups))
    k = int(max(2, min(n_splits, len(uniq))))
    out = []
    for r in range(n_repeats):
        rng = np.random.RandomState(seed + 1000 * r)
        sh = uniq.copy()
        rng.shuffle(sh)
        for f, chunk in enumerate(np.array_split(sh, k)):
            test = np.isin(groups, chunk)
            out.append((r, f, idx_all[~test], idx_all[test]))
    return out


# =============================================================================
# 5. SIGNAL SELECTION
# =============================================================================
def stage1_variance(frame, candidates):
    rows = []
    for f in candidates:
        x = frame[f].values.astype(float)
        mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
        cv = sd / abs(mu) if mu != 0 else np.inf
        rows.append(dict(feature=f, mean=mu, sd=sd, cv=cv, kept=bool(cv >= CV_VARIANCE_THRESHOLD)))
    df = pd.DataFrame(rows).sort_values("cv", ascending=False)
    return [r.feature for r in df.itertuples() if r.kept], df


def stage2_pearson(frame, features):
    y = frame["__y"].values.astype(float)
    M = frame[features].values.astype(float)
    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(M, rowvar=False)
    tcorr = {f: abs(float(np.corrcoef(M[:, i], y)[0, 1])) for i, f in enumerate(features)}
    dropped, pairs = set(), []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            r = corr[i, j]
            if not np.isfinite(r) or abs(r) < PEARSON_CORR_THRESHOLD:
                continue
            fi, fj = features[i], features[j]
            if fi in dropped or fj in dropped:
                continue
            loser = fi if tcorr[fi] < tcorr[fj] else fj
            dropped.add(loser)
            pairs.append(dict(a=fi, b=fj, r=float(r), dropped=loser))
    return [f for f in features if f not in dropped], pairs


def stage3_importance(frame, features):
    """Out-of-fold permutation importance of the KAN in a shot-grouped fourfold
    CV, normalised per fold.  A signal is kept when its mean importance exceeds
    twice its standard deviation over the folds; the top signal is always kept."""
    y, shots = frame["__y"].values.astype(float), frame["__shot"].values
    X, _ = design_matrix(frame, features)
    imps, errs = [], []
    for _, _, tr, te in grouped_splits(shots, FS_CV_FOLDS, 1):
        est = fit_kan(None, X[tr], y[tr], shots[tr])
        errs.append(rmse(y[te], est.predict(X[te])))
        pi = permutation_importance(est, X[te], y[te], n_repeats=PERMUTATION_N_REPEATS,
                                    random_state=RANDOM_STATE, n_jobs=1,
                                    scoring="neg_root_mean_squared_error")
        imp = np.clip(np.asarray(pi.importances_mean)[:len(features)], 0, None)
        lo, hi = imp.min(), imp.max()
        imps.append((imp - lo) / (hi - lo) if hi > lo else np.zeros_like(imp))
    imps = np.vstack(imps)
    mean, sd = imps.mean(axis=0), imps.std(axis=0, ddof=1)
    peak = mean.max() if mean.max() > 0 else 1.0
    df = pd.DataFrame(dict(feature=features, importance=mean / peak, sd=sd / peak))
    df["two_sigma"] = df["importance"] - 2 * df["sd"] > 0
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    kept = list(df.loc[df["two_sigma"], "feature"])
    return dict(importance=df, selected=kept or [df.loc[0, "feature"]],
                rule="two-sigma" if kept else "top signal", cv_rmse=float(np.mean(errs)))


def run_feature_selection(frame):
    s1, var_df = stage1_variance(frame, CANDIDATE_FEATURES)
    s2, pairs = stage2_pearson(frame, s1)
    s3 = stage3_importance(frame, s2)
    selected, by_design = list(s3["selected"]), []
    if ALWAYS_KEEP_CAVITY_FEATURES:
        for f in OWN_CAVITY_FEATURES:
            if f in s2 and f not in selected:
                selected.append(f)
                by_design.append(f)
    order = {f: i for i, f in enumerate(s3["importance"]["feature"])}
    selected = sorted(dict.fromkeys(selected), key=lambda f: order.get(f, 99))
    return dict(stage1=s1, stage2=s2, selected=selected, by_design=by_design, rule=s3["rule"],
                importance=s3["importance"], variance=var_df, pairs=pairs, cv_rmse=s3["cv_rmse"])


# =============================================================================
# 6. SEARCH SPACE, OBJECTIVE AND TUNERS
# =============================================================================
# One search space for every tuner.  The continuous tuners work in the unit cube
# [0,1]^5 and decode; the grid is a subset of the same space.
HIDDEN_CHOICES = [(8, 4), (16, 8), (32, 16)]
SPACE = [
    dict(name="hidden_dims", kind="cat", choices=HIDDEN_CHOICES),
    dict(name="n_grid", kind="int", low=3, high=10),
    dict(name="lr", kind="log", low=1e-4, high=1e-2),
    dict(name="weight_decay", kind="log", low=1e-6, high=1e-2),
    dict(name="grid_update_epoch", kind="int", low=5, high=50),
]
DIM = len(SPACE)
GRID = {"hidden_dims": HIDDEN_CHOICES, "n_grid": [3, 5, 7], "lr": [5e-4, 2e-3, 5e-3],
        "weight_decay": [1e-5, 1e-3], "grid_update_epoch": [20]}      # 54 settings
GRID_QUICK = {"hidden_dims": [(8, 4), (16, 8)], "n_grid": [3, 5], "lr": [2e-3, 5e-3],
              "weight_decay": [1e-4], "grid_update_epoch": [10]}      # 8 settings

POP_SIZE = 6                 # PSO, GWO and SKF: 6 agents x 9 iterations = 54
BO_N_STARTUP = 10            # BO: 10 random starting points + 44 guided = 54
TUNER_SETTINGS = {
    "grid": dict(grid="54 settings (3 x 3 x 3 x 2 x 1)"),
    "pso": dict(particles=POP_SIZE, inertia_w=0.7, c1=1.5, c2=1.5, v_max=0.2),
    "gwo": dict(wolves=POP_SIZE, a_start=2.0, a_end=0.0),
    "skf": dict(agents=POP_SIZE, P0=1000.0, Q=0.5, R=0.5),
    "bo": dict(sampler="GP-EI (Optuna GPSampler)", n_startup=BO_N_STARTUP),
}


def grid_configs():
    g = GRID_QUICK if QUICK else GRID
    return [dict(zip(g, vals)) for vals in itertools.product(*g.values())]


def default_budget():
    return len(grid_configs())


def decode(u):
    """Map a point of [0,1]^5 to a KAN configuration."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    cfg = {}
    for x, s in zip(u, SPACE):
        if s["kind"] == "cat":
            i = min(int(x * len(s["choices"])), len(s["choices"]) - 1)
            cfg[s["name"]] = s["choices"][i]
        elif s["kind"] == "int":
            cfg[s["name"]] = int(round(s["low"] + x * (s["high"] - s["low"])))
        else:
            lo, hi = np.log10(s["low"]), np.log10(s["high"])
            cfg[s["name"]] = float(10 ** (lo + x * (hi - lo)))
    if QUICK:
        cfg["grid_update_epoch"] = min(cfg["grid_update_epoch"], 20)
    return cfg


def config_key(cfg):
    """Canonical key; floats rounded so that near-identical points share a cache entry."""
    parts = []
    for s in SPACE:
        v = cfg[s["name"]]
        parts.append(f"{float(v):.4g}" if s["kind"] == "log" else str(v))
    return "|".join(parts)


def check_in_space(cfg):
    """Stop when a tuner proposes a setting outside the common search space."""
    for p in SPACE:
        v = cfg[p["name"]]
        ok = v in p["choices"] if p["kind"] == "cat" else p["low"] * (1 - 1e-9) <= v <= p["high"] * (1 + 1e-9)
        if not ok:
            raise ValueError(f"{p['name']} = {v} lies outside the search space")


class Objective:
    """RMSE of a KAN setting in the inner shot-grouped CV.  The inner splits are
    fixed per outer fold, so every tuner sees the same folds.  Every call counts
    against the budget; a setting that the same run has already evaluated is
    served from the cache (reported as a duplicate, no training time)."""

    def __init__(self, X, y, shots, budget):
        self.X, self.y, self.shots = X, y, np.asarray(shots)
        self.splits = grouped_splits(self.shots, INNER_FOLDS, 1, seed=RANDOM_STATE + 7)
        self.budget = int(budget)
        self.cache, self.history, self.t0 = {}, [], None

    @property
    def n_evals(self):
        return len(self.history)

    @property
    def exhausted(self):
        return self.n_evals >= self.budget

    def __call__(self, cfg):
        if self.exhausted:
            raise RuntimeError("evaluation budget exhausted")
        check_in_space(cfg)
        self.t0 = self.t0 or time.time()
        key, t1 = config_key(cfg), time.time()
        dup = key in self.cache
        if not dup:
            rm = [rmse(self.y[te], fit_kan(cfg, self.X[tr], self.y[tr], self.shots[tr]).predict(self.X[te]))
                  for _, _, tr, te in self.splits]
            score = float(np.mean(rm))
            self.cache[key] = score if np.isfinite(score) else 1e12
        score = self.cache[key]
        best = min([h["rmse"] for h in self.history] + [score])
        self.history.append(dict(eval=self.n_evals + 1, config=json.dumps(cfg, default=str), rmse=score,
                                 best_so_far=best, duplicate=dup, seconds=time.time() - t1,
                                 elapsed=time.time() - self.t0))
        return score


def _as_cfg(d):
    d = dict(json.loads(d) if isinstance(d, str) else d)
    d["hidden_dims"] = tuple(d["hidden_dims"])
    return d


# ── Grid search (baseline) ──────────────────────────────────────────────────
def tune_grid(obj, seed=0):
    """Exhaustive grid in a fixed random order (GRID_ORDER_SEED), so that its
    best-so-far curve is comparable; the final result does not depend on it."""
    cfgs = grid_configs()
    order = np.random.RandomState(GRID_ORDER_SEED).permutation(len(cfgs))
    for cfg in (cfgs[i] for i in order):
        if obj.exhausted:
            break
        obj(cfg)


# ── Particle swarm optimisation (Kennedy and Eberhart 1995) ─────────────────
def tune_pso(obj, seed=0):
    rng = np.random.RandomState(seed)
    st = TUNER_SETTINGS["pso"]
    n = st["particles"]
    X = rng.rand(n, DIM)
    V = rng.uniform(-st["v_max"], st["v_max"], (n, DIM))
    pbest, pval = X.copy(), np.full(n, np.inf)
    gbest, gval = X[0].copy(), np.inf
    while not obj.exhausted:
        for i in range(n):
            if obj.exhausted:
                return
            f = obj(decode(X[i]))
            if f < pval[i]:
                pbest[i], pval[i] = X[i].copy(), f
            if f < gval:
                gbest, gval = X[i].copy(), f
        r1, r2 = rng.rand(n, DIM), rng.rand(n, DIM)
        V = st["inertia_w"] * V + st["c1"] * r1 * (pbest - X) + st["c2"] * r2 * (gbest - X)
        V = np.clip(V, -st["v_max"], st["v_max"])
        X = np.clip(X + V, 0.0, 1.0)


# ── Grey wolf optimiser (Mirjalili, Mirjalili and Lewis 2014) ───────────────
def tune_gwo(obj, seed=0):
    rng = np.random.RandomState(seed)
    st = TUNER_SETTINGS["gwo"]
    n = st["wolves"]
    n_iter = int(np.ceil(obj.budget / n))
    X = rng.rand(n, DIM)
    leaders = []                                   # (fitness, position) best three
    for t in range(n_iter):
        for i in range(n):
            if obj.exhausted:
                return
            f = obj(decode(X[i]))
            leaders.append((f, X[i].copy()))
        leaders = sorted(leaders, key=lambda z: z[0])[:3]
        while len(leaders) < 3:
            leaders.append(leaders[-1])
        a = st["a_start"] - (st["a_start"] - st["a_end"]) * (t + 1) / n_iter
        new = np.zeros_like(X)
        for i in range(n):
            pos = []
            for _, L in leaders:
                A = 2 * a * rng.rand(DIM) - a
                Cc = 2 * rng.rand(DIM)
                D = np.abs(Cc * L - X[i])
                pos.append(L - A * D)
            new[i] = np.mean(pos, axis=0)
        X = np.clip(new, 0.0, 1.0)


# ── Simulated Kalman filter (Ibrahim, Abdul Aziz, Ab Aziz et al. 2016) ──────
def tune_skf(obj, seed=0):
    """Each agent is a Kalman estimate of the optimum.  Per iteration:
    predict  X(t|t) = X(t),  P(t|t) = P(t) + Q
    measure  Z = X(t|t) + sin(2*pi*rand) * |X(t|t) - X_best|
    gain     K = P(t|t) / (P(t|t) + R)
    update   X(t+1) = X(t|t) + K (Z - X(t|t)),  P(t+1) = (1 - K) P(t|t)
    with P0 = 1000, Q = R = 0.5 (the published defaults)."""
    rng = np.random.RandomState(seed)
    st = TUNER_SETTINGS["skf"]
    n = st["agents"]
    X = rng.rand(n, DIM)
    P = np.full((n, DIM), st["P0"])
    xbest, fbest = X[0].copy(), np.inf
    while not obj.exhausted:
        for i in range(n):
            if obj.exhausted:
                return
            f = obj(decode(X[i]))
            if f < fbest:
                xbest, fbest = X[i].copy(), f
        P = P + st["Q"]                                         # predict
        Z = X + np.sin(2 * np.pi * rng.rand(n, DIM)) * np.abs(X - xbest)   # measure
        K = P / (P + st["R"])                                   # gain
        X = np.clip(X + K * (Z - X), 0.0, 1.0)                 # estimate
        P = (1.0 - K) * P


# ── Bayesian optimisation (Gaussian process, expected improvement) ──────────
BO_SAMPLER = "gp"


def tune_bo(obj, seed=0):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_start = min(BO_N_STARTUP, max(2, obj.budget // 4))
    if BO_SAMPLER == "gp" and hasattr(optuna.samplers, "GPSampler"):
        sampler = optuna.samplers.GPSampler(seed=seed, n_startup_trials=n_start)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_start)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    labels = [str(h) for h in HIDDEN_CHOICES]

    def f(trial):
        cfg = {}
        for p in SPACE:                                   # the same space as every other tuner
            if p["kind"] == "cat":
                cfg[p["name"]] = p["choices"][labels.index(trial.suggest_categorical(p["name"], labels))]
            elif p["kind"] == "int":
                cfg[p["name"]] = trial.suggest_int(p["name"], p["low"], p["high"])
            else:
                cfg[p["name"]] = trial.suggest_float(p["name"], p["low"], p["high"], log=True)
        if QUICK:
            cfg["grid_update_epoch"] = min(cfg["grid_update_epoch"], 20)
        return obj(cfg)

    study.optimize(f, n_trials=obj.budget - obj.n_evals)


TUNER_FUNCS = {"grid": tune_grid, "pso": tune_pso, "gwo": tune_gwo, "skf": tune_skf, "bo": tune_bo}


def incumbents(history):
    """Every setting that was the best one so far: evaluation, setting, inner RMSE.
    The last entry is the final choice of the tuner."""
    out, best = [], np.inf
    for h in history:
        if h["rmse"] < best:
            best = h["rmse"]
            out.append(dict(eval=h["eval"], params=_as_cfg(h["config"]), inner_rmse=h["rmse"]))
    return out


def run_tuner(name, X, y, shots, seed, budget):
    obj = Objective(X, y, shots, budget)
    w0, c0 = time.time(), time.process_time()
    TUNER_FUNCS[name](obj, seed=seed)
    wall, cpu = time.time() - w0, time.process_time() - c0
    inc = incumbents(obj.history)
    return dict(params=inc[-1]["params"], inner_rmse=inc[-1]["inner_rmse"], incumbents=inc,
                history=obj.history, tune_seconds=wall, tune_cpu_seconds=cpu, n_evals=obj.n_evals,
                n_duplicates=int(sum(h["duplicate"] for h in obj.history)))


def evals_to_within(history, frac=0.01):
    """First evaluation whose best value so far is within frac of the final best."""
    b = np.array([h["best_so_far"] for h in history])
    return int(np.argmax(b <= b[-1] * (1 + frac)) + 1)


def setup_effort():
    rows = []
    for t in TUNERS:
        src = inspect.getsource(TUNER_FUNCS[t]).split('"""')
        code = "\n".join(src[0::2])                        # without the docstring
        loc = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        rows.append(dict(tuner=TUNER_LABEL[t], control_parameters=0 if t == "grid" else len(TUNER_SETTINGS[t]),
                         settings=json.dumps(TUNER_SETTINGS[t]), lines_of_code=loc,
                         extra_package="Optuna" if t == "bo" else "none", stochastic=t in STOCHASTIC_TUNERS))
    return pd.DataFrame(rows)


# =============================================================================
# 7. STATISTICS
# =============================================================================
def wilcoxon_rank_biserial(a, b):
    """Paired two-sided Wilcoxon signed-rank test of a vs b (lower = better)
    and the matched-pairs rank-biserial correlation
        r = (W+ - W-) / (W+ + W-),  d = a - b.
    r < 0 means a has the lower (better) values.  |r| 0.1 small, 0.3
    medium, 0.5 large (Kerby 2014)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    d = d[d != 0]
    n = len(d)
    if n < 2:
        return dict(n=int(n), statistic=np.nan, p_value=np.nan, r_rb=np.nan)
    r = rankdata(np.abs(d))
    wp, wm = float(r[d > 0].sum()), float(r[d < 0].sum())
    r_rb = (wp - wm) / (wp + wm)
    try:
        res = sp_stats.wilcoxon(a[ok], b[ok], zero_method="wilcox", alternative="two-sided")
        stat, p = float(res.statistic), float(res.pvalue)
    except ValueError:
        stat, p = np.nan, np.nan
    return dict(n=int(n), statistic=stat, p_value=p, r_rb=float(r_rb))


def effect_label(r):
    r = abs(r) if np.isfinite(r) else 0.0
    return "large" if r >= 0.5 else "medium" if r >= 0.3 else "small" if r >= 0.1 else "negligible"


def holm(p_values, alpha=0.05):
    """Holm step-down adjustment."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))
    adj = np.ones(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * (p[i] if np.isfinite(p[i]) else 1.0)
        running = max(running, min(val, 1.0))
        adj[i] = running
    return adj, adj < alpha


NEMENYI_Q05 = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(mat, labels):
    """Friedman test on a (blocks x methods) matrix of errors (lower is
    better), mean ranks and the Nemenyi critical difference at alpha = 0.05
    (Demsar 2006)."""
    mat = np.asarray(mat, float)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n_blocks, k = mat.shape
    if k < 3 or n_blocks < 2:
        return None
    stat, p = sp_stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
    ranks = np.apply_along_axis(rankdata, 1, mat)
    mean_ranks = ranks.mean(axis=0)
    cd = NEMENYI_Q05.get(k, 3.164) * np.sqrt(k * (k + 1) / (6.0 * n_blocks))
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            pairs.append(dict(a=labels[i], b=labels[j], rank_diff=float(diff),
                              significant=bool(diff > cd)))
    return dict(statistic=float(stat), p_value=float(p), labels=list(labels),
                mean_ranks=[float(v) for v in mean_ranks], n_blocks=int(n_blocks),
                k=int(k), critical_difference=float(cd), pairs=pairs)


def kendalls_w(rank_matrix):
    """Kendall's W on a (raters x items) rank matrix."""
    R = np.asarray(rank_matrix, dtype=float)
    m, k = R.shape
    if m < 2 or k < 2:
        return None
    Rj = R.sum(axis=0)
    S = float(np.sum((Rj - Rj.mean()) ** 2))
    W = 12.0 * S / (m ** 2 * (k ** 3 - k))
    chi2 = m * (k - 1) * W
    p = 1.0 - sp_stats.chi2.cdf(chi2, df=k - 1)
    return dict(W=float(W), chi2=float(chi2), df=int(k - 1), p_value=float(p),
                m_raters=int(m), k_items=int(k))


def kendall_verdict(W):
    return ("strong agreement" if W >= 0.7 else
            "moderate agreement" if W >= 0.4 else "weak agreement")


# =============================================================================
# 8. FINE-TUNING
# =============================================================================
def finetune(est, X, y, lam):
    """Copy of a source model whose KAN is trained on (X, y) with the L2-SP
    penalty lam * mean((theta - theta_A)^2) (Li et al. 2018).  Scalers and
    spline grids stay those of mould A.  Full-batch Adam, no early stopping."""
    est2 = copy.deepcopy(est)
    scaler, kan = unwrap(est2)
    Xs = torch.tensor(scaler.transform(np.asarray(X, float)), dtype=torch.float32)
    ys = torch.tensor(est2.transformer_.transform(np.asarray(y, float).reshape(-1, 1)).ravel(),
                      dtype=torch.float32)
    net = kan.net_
    params = list(net.parameters())
    theta0 = [p.detach().clone() for p in params]
    n_par = float(sum(p.numel() for p in params))
    opt = optim.Adam(params, lr=FT_LR)
    net.train()
    for _ in range(FT_EPOCHS):
        opt.zero_grad()
        loss = torch.mean((net(Xs) - ys) ** 2)
        loss = loss + lam * sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0)) / n_par
        loss.backward()
        nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
    net.eval()
    return est2


def choose_lambda(est, X, y, shots):
    """Shot-grouped CV on the labelled target shots only, same folds for every model."""
    splits = grouped_splits(shots, FT_INNER_FOLDS, 1)
    err = [sum(float(np.sum((finetune(est, X[tr], y[tr], lam).predict(X[te]) - y[te]) ** 2))
               for _, _, tr, te in splits) for lam in FT_LAMBDAS]
    return FT_LAMBDAS[int(np.argmin(err))]


# =============================================================================
# 9. HELPERS OF THE STAGES
# =============================================================================
def json_default(o):
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def seeds_for(tuner, n_seeds):
    """Grid search is deterministic and runs once (seed 0)."""
    return list(range(n_seeds)) if tuner in STOCHASTIC_TUNERS else [0]


def runs_of(tuners, n_seeds):
    """(tuner, seed) pairs, seed-major, so that parallel jobs mix all tuners."""
    return [(t, s) for s in range(n_seeds) for t in tuners if s in seeds_for(t, n_seeds)]


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def hp_columns(cfg):
    cfg = _as_cfg(cfg)
    hd = cfg["hidden_dims"]
    return dict(hp_hidden=str(hd), hp_hidden_units=int(sum(hd)), hp_n_grid=int(cfg["n_grid"]),
                hp_lr=float(cfg["lr"]), hp_weight_decay=float(cfg["weight_decay"]),
                hp_grid_update_epoch=int(cfg["grid_update_epoch"]))


def prepare_mould(data_dir, mould, char, logger=None):
    df, path = load_mould_data(data_dir, mould, char)
    n_raw, shots_raw = len(df), df[SHOT_KEY].nunique()
    frame, n_missing = engineer_features(df)
    frame, prep = preprocess_target(frame, logger, f"mould {mould}")
    prep.update(file=os.path.basename(path), n_raw=int(n_raw), shots_raw=int(shots_raw),
                n_missing_dropped=int(n_missing))
    return frame, prep


def split_labelled(frame):
    """The first LABEL_FRACTION of the shots in time are labelled, the rest is tested."""
    order = shots_in_time_order(frame)
    n_lab = int(round(LABEL_FRACTION * len(order)))
    return frame["__shot"].isin(set(order[:n_lab])).values, n_lab, len(order) - n_lab


def network_info(est):
    k = unwrap(est)[1]
    return dict(epochs_run=k.epochs_run_, best_epoch=k.best_epoch_, grid_updated=bool(k.grid_updated_),
                kan_parameters=k.n_parameters())


# =============================================================================
# STAGE 1 - DATA OVERVIEW
# =============================================================================
def data_overview(args, logger):
    rows = []
    for ch in args.chars:
        sc = CHAR_META[ch]["scale"]
        for md in [SOURCE_MOULD] + TARGET_MOULDS:
            if find_data_file(args.data_dir, md, ch) is None:
                continue
            fr, prep = prepare_mould(args.data_dir, md, ch)
            y, t = fr["__y"].values * sc, pd.to_datetime(fr["__time"], errors="coerce")
            row = dict(characteristic=ch, mould=md, parts_raw=prep["n_raw"], shots_raw=prep["shots_raw"],
                       parts_dropped_missing=prep["n_missing_dropped"], parts_removed_MAD=prep["n_removed"],
                       parts=prep["n_after"], shots=prep["n_shots_after"], transform=prep["transform"],
                       mean=float(np.mean(y)), sd=float(np.std(y, ddof=1)), min=float(np.min(y)),
                       max=float(np.max(y)), unit=CHAR_META[ch]["report_unit"])
            if md != SOURCE_MOULD:
                lab, n_lab, n_ev = split_labelled(fr)
                row.update(first=str(t.min()), last=str(t.max()), label_shots=n_lab, test_shots=n_ev,
                           label_parts=int(lab.sum()), test_parts=int((~lab).sum()),
                           shift_of_mean=float(y[~lab].mean() - y[lab].mean()),
                           shift_in_sd=float((y[~lab].mean() - y[lab].mean()) / np.std(y, ddof=1)),
                           rmse_label_mean=rmse(y[~lab], np.full((~lab).sum(), y[lab].mean())))
            rows.append(row)
    T = pd.DataFrame(rows)
    os.makedirs(os.path.join(args.out_dir, "Summary"), exist_ok=True)
    T.to_csv(os.path.join(args.out_dir, "Summary", "Table_Data.csv"), index=False)
    logger.info("\n  DATA (after preprocessing)")
    for r in T.itertuples():
        logger.info(f"    {r.characteristic:<10}{r.mould}: {r.parts} parts, {r.shots} shots")
    return T


# =============================================================================
# JOBS
# =============================================================================
# Every job writes its own checkpoint:
#   fs      signal selection of one outer training partition (or all of mould A)
#   cv      one tuner x search seed on one outer fold
#   deploy  one tuner x search seed on all of mould A
#   timing  one tuner x repetition on outer fold 1, search only
#   ft      the ten networks of one deployment run on one target mould
def _worker_init(settings):
    global N_NET_SEEDS, THREADS
    if settings["quick"]:
        set_quick()
    N_NET_SEEDS, THREADS = settings["net_seeds"], settings["threads"]
    torch.set_num_threads(THREADS)
    warnings.filterwarnings("ignore")


def _job_name(j):
    parts = [j["kind"], j["char"], j.get("mould") and f"mould {j['mould']}",
             TUNER_LABEL.get(j.get("tuner"), None), None if j.get("seed") is None else f"s{j['seed']}",
             j.get("part")]
    return " ".join(str(p) for p in parts if p)


def run_job(job):
    if not os.path.exists(job["ck"]):
        _dump({"fs": run_fs_job, "cv": run_cv_job, "deploy": run_deploy_job, "timing": run_timing_job,
               "ft": run_ft_job}[job["kind"]](job), job["ck"])
    return job["ck"]


def run_jobs(jobs, args, logger, label, n_workers=None, keep_order=False):
    """Run the jobs whose checkpoint does not exist yet.  Returns True when all are done."""
    pending = [j for j in jobs if not os.path.exists(j["ck"])]
    logger.info(f"\n  {label}: {len(jobs)} jobs, {len(jobs) - len(pending)} already done")
    if not pending:
        return True
    if not keep_order:
        pending.sort(key=lambda j: -j["cost"])                  # longest first
    n = min(n_workers or args.jobs, len(pending))
    t0, done, failed = time.time(), 0, []

    def report(j, exc=None):
        nonlocal done
        done += 1
        if exc is not None:
            failed.append(_job_name(j))
            logger.info(f"    {_job_name(j)} FAILED: {exc}")
            return
        el = time.time() - t0
        logger.info(f"    [{done}/{len(pending)}] {_job_name(j)} done, elapsed {el / 3600:.2f} h")

    if n <= 1:
        for j in pending:
            try:
                run_job(j)
                report(j)
            except Exception as exc:
                report(j, f"{exc}\n{traceback.format_exc()}")
    else:
        settings = dict(quick=QUICK, net_seeds=N_NET_SEEDS, threads=THREADS)
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                                 initializer=_worker_init, initargs=(settings,)) as ex:
            futs = {ex.submit(run_job, j): j for j in pending}
            for fu in as_completed(futs):
                report(futs[fu], fu.exception())
    if failed:
        logger.info(f"  {len(failed)} jobs failed, run the script again to retry: {failed}")
    return not failed


def run_fs_job(job):
    frame = job["frame"] if job["tr"] is None else job["frame"].iloc[job["tr"]].reset_index(drop=True)
    t0 = time.time()
    fs = run_feature_selection(frame)
    fs["seconds"] = time.time() - t0
    d = os.path.join(job["out_char"], "SignalSelection")
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f"{job['char']}_{job['part']}")
    fs["importance"].assign(selected=lambda t: t.feature.isin(fs["selected"]),
                            by_design=lambda t: t.feature.isin(fs["by_design"])
                            ).to_csv(f"{stem}_Importance.csv", index=False)
    fs["variance"].to_csv(f"{stem}_Variance.csv", index=False)
    pd.DataFrame(fs["pairs"], columns=["a", "b", "r", "dropped"]).to_csv(f"{stem}_CorrelatedPairs.csv", index=False)
    return fs


def run_cv_job(job):
    """Tune on the outer training partition, then train every incumbent of the
    search with all network seeds and test it on the outer fold."""
    fr, tr, te = job["frame"], job["tr"], job["te"]
    X, _ = design_matrix(fr, job["feats"])
    y, shots = fr["__y"].values.astype(float), fr["__shot"].values
    res = run_tuner(job["tuner"], X[tr], y[tr], shots[tr], job["seed"], job["budget"])
    for inc in res["incumbents"]:
        nets = fit_networks(inc["params"], X[tr], y[tr], shots[tr])
        pred = np.vstack([m.predict(X[te]) for m in nets])
        inc["test_rmse"] = [rmse(y[te], p) for p in pred]
    res.update(pred=pred, networks=[network_info(m) for m in nets], test_index=te, tuner=job["tuner"],
               seed=job["seed"], fold=job["fold"], features=job["feats"])
    return res


def run_deploy_job(job):
    fr = job["frame"]
    X, _ = design_matrix(fr, job["feats"])
    y, shots = fr["__y"].values.astype(float), fr["__shot"].values
    res = run_tuner(job["tuner"], X, y, shots, job["seed"], job["budget"])
    res.update(estimators=fit_networks(res["params"], X, y, shots), tuner=job["tuner"], seed=job["seed"],
               features=job["feats"], char=job["char"])
    return res


def run_timing_job(job):
    fr, tr = job["frame"], job["tr"]
    X, _ = design_matrix(fr, job["feats"])
    y, shots = fr["__y"].values.astype(float), fr["__shot"].values
    seed = job["seed"] if job["tuner"] in STOCHASTIC_TUNERS else 0
    return run_tuner(job["tuner"], X[tr], y[tr], shots[tr], seed, job["budget"])


def run_ft_job(job):
    """Fine-tune the ten networks of one deployment run on one target mould and
    train the same setting from scratch on the labelled target shots."""
    src = _load(job["source"])
    fr, lab = job["frame"], job["lab"]
    X, _ = design_matrix(fr, src["features"])
    y, shots = fr["__y"].values.astype(float), fr["__shot"].values
    out = dict(char=job["char"], mould=job["mould"], tuner=job["tuner"], seed=job["seed"],
               params=src["params"], lam=[], pred_ft=[], pred_sc=[], sec_ft=[], y=y[~lab],
               shot=shots[~lab], cavity=fr["__cav"].values[~lab], time=fr["__time"].values[~lab])
    for s, est in zip(net_seeds(), src["estimators"]):
        t0 = time.time()
        lam = choose_lambda(est, X[lab], y[lab], shots[lab])
        out["pred_ft"].append(finetune(est, X[lab], y[lab], lam).predict(X[~lab]))
        out["sec_ft"].append(time.time() - t0)
        out["lam"].append(lam)
        out["pred_sc"].append(fit_kan(src["params"], X[lab], y[lab], shots[lab], seed=s).predict(X[~lab]))
    out["pred_ft"], out["pred_sc"] = np.vstack(out["pred_ft"]), np.vstack(out["pred_sc"])
    return out


# =============================================================================
# STAGE 2 - TUNING ON MOULD A
# =============================================================================
def _ck(args, ch, name):
    return os.path.join(args.out_dir, "MouldA", ch, "checkpoints", name)


def load_mouldA(args, logger=None):
    frames, splits = {}, {}
    for ch in args.chars:
        out_char = os.path.join(args.out_dir, "MouldA", ch)
        os.makedirs(os.path.join(out_char, "checkpoints"), exist_ok=True)
        frames[ch], prep = prepare_mould(args.data_dir, SOURCE_MOULD, ch, logger)
        with open(os.path.join(out_char, f"{ch}_Preprocessing.json"), "w") as fh:
            json.dump(prep, fh, indent=2, default=json_default)
        splits[ch] = [(f, tr, te) for _, f, tr, te in grouped_splits(frames[ch]["__shot"].values, OUTER_FOLDS, 1)]
    return frames, splits


def tune_all(args, logger):
    frames, splits = load_mouldA(args, logger)
    jobs = []
    for ch in args.chars:
        out_char = os.path.join(args.out_dir, "MouldA", ch)
        base = dict(kind="fs", char=ch, frame=frames[ch], out_char=out_char)
        for f, tr, te in splits[ch]:
            jobs.append(dict(base, part=f"fold{f + 1}", tr=tr, ck=_ck(args, ch, f"fs_f{f}.pkl"), cost=len(tr)))
        jobs.append(dict(base, part="deploy", tr=None, ck=_ck(args, ch, "fs_deploy.pkl"), cost=len(frames[ch])))
    if not run_jobs(jobs, args, logger, "SIGNAL SELECTION"):
        sys.exit("signal selection incomplete, run the script again")
    jobs = []
    for ch in args.chars:
        base = dict(char=ch, frame=frames[ch], budget=args.budget)
        for t, s in runs_of(args.tuners, args.seeds):
            for f, tr, te in splits[ch]:
                jobs.append(dict(base, kind="cv", tuner=t, seed=s, fold=f, part=f"fold{f + 1}", tr=tr, te=te,
                                 feats=_load(_ck(args, ch, f"fs_f{f}.pkl"))["selected"], cost=len(tr),
                                 ck=_ck(args, ch, f"cv_{t}_s{s}_f{f}.pkl")))
            jobs.append(dict(base, kind="deploy", tuner=t, seed=s, cost=len(frames[ch]),
                             feats=_load(_ck(args, ch, "fs_deploy.pkl"))["selected"],
                             ck=_ck(args, ch, f"deploy_{t}_s{s}.pkl")))
    run_jobs(jobs, args, logger, "TUNING AND TRAINING WITH ALL NETWORK SEEDS")
    for ch in args.chars:
        assemble_mouldA(args, ch, frames[ch], splits[ch], logger)


def assemble_mouldA(args, ch, frame, splits, logger):
    """Tables of mould A from the checkpoints."""
    out_char, scale = os.path.join(args.out_dir, "MouldA", ch), CHAR_META[ch]["scale"]
    y = frame["__y"].values
    missing = [(t, s, f) for t, s in runs_of(args.tuners, args.seeds) for f, _, _ in splits
               if not os.path.exists(_ck(args, ch, f"cv_{t}_s{s}_f{f}.pkl"))]
    if missing:
        logger.info(f"  {ch}: {len(missing)} runs missing, no summary written")
        return
    sel = Counter()
    for f, _, _ in splits:
        sel.update(_load(_ck(args, ch, f"fs_f{f}.pkl"))["selected"])
    final = _load(_ck(args, ch, "fs_deploy.pkl"))["selected"]
    pd.DataFrame([dict(signal=k, folds=v, in_final_set=k in final) for k, v in sel.most_common()]).to_csv(
        os.path.join(out_char, f"{ch}_SelectedSignals.csv"), index=False)
    ev, runs, nets, incs, preds = [], [], [], [], {}
    for t, s in runs_of(args.tuners, args.seeds):
        for f, tr, te in splits:
            r = _load(_ck(args, ch, f"cv_{t}_s{s}_f{f}.pkl"))
            key = dict(characteristic=ch, tuner=t, seed=s, fold=f + 1)
            ev += [dict(key, **h, **hp_columns(h["config"])) for h in r["history"]]
            test = np.array([np.mean(i["test_rmse"]) for i in r["incumbents"]]) * scale
            incs += [dict(key, eval=i["eval"], inner_rmse=i["inner_rmse"] * scale, test_rmse=v,
                          test_rmse_sd=float(np.std(i["test_rmse"], ddof=1)) * scale,
                          config=json.dumps(i["params"])) for i, v in zip(r["incumbents"], test)]
            runs.append(dict(key, **hp_columns(r["params"]), signals="; ".join(r["features"]),
                             inner_rmse=r["inner_rmse"] * scale, test_rmse=test[-1],
                             test_rmse_sd_networks=float(np.std(r["incumbents"][-1]["test_rmse"], ddof=1)) * scale,
                             overtuning_pct=100 * (test[-1] / test.min() - 1),
                             test_validation_gap_pct=100 * (test[-1] / (r["inner_rmse"] * scale) - 1),
                             evals_to_1pct=evals_to_within(r["history"]), n_incumbents=len(test),
                             n_evals=r["n_evals"], n_duplicates=r["n_duplicates"],
                             tune_seconds_parallel=r["tune_seconds"]))
            for i, (n, p, info) in enumerate(zip(net_seeds(), r["pred"], r["networks"])):
                nets.append(dict(key, net_seed=n, rmse=r["incumbents"][-1]["test_rmse"][i] * scale, **info))
                preds.setdefault(f"pred_{t}_s{s}_n{n}", np.full(len(y), np.nan))[te] = p
    fold_of = np.zeros(len(y), int)
    for f, _, te in splits:
        fold_of[te] = f + 1
    P = pd.DataFrame(preds)
    pd.concat([frame[["__shot", "__cav", "__y"]].assign(fold=fold_of), P], axis=1).to_csv(
        os.path.join(out_char, f"{ch}_Predictions.csv"), index=False, float_format="%.8g")
    pooled = pd.DataFrame([dict(characteristic=ch, tuner=c.split("_")[1], seed=int(c.split("_")[2][1:]),
                                net_seed=int(c.split("_")[3][1:]), rmse=rmse(y, P[c]) * scale) for c in P])
    for name, df in [("Evaluations", pd.DataFrame(ev)), ("Runs", pd.DataFrame(runs)),
                     ("Networks", pd.DataFrame(nets)), ("Incumbents", pd.DataFrame(incs)),
                     ("PooledRMSE", pooled)]:
        df.to_csv(os.path.join(out_char, f"{ch}_{name}.csv"), index=False)
    dep = [_load(p) for p in sorted(glob.glob(_ck(args, ch, "deploy_*.pkl")))]
    pd.DataFrame([dict(characteristic=ch, tuner=d["tuner"], seed=d["seed"], **hp_columns(d["params"]),
                       inner_rmse=d["inner_rmse"] * scale, signals="; ".join(d["features"])) for d in dep]
                 ).to_csv(os.path.join(out_char, f"{ch}_Deployment.csv"), index=False)
    logger.info(f"  {ch}: tables of mould A written")


# =============================================================================
# STAGE 3 - CLEAN TIMING
# =============================================================================
def clean_timing(args, logger):
    """Tuning time on outer fold 1.  The five tuners of one repetition run at the
    same time, one thread each, so that all of them see the same machine load."""
    frames, splits = load_mouldA(args)
    ok, all_jobs = True, []
    for ch in args.chars:
        if not os.path.exists(_ck(args, ch, "fs_f0.pkl")):
            logger.info(f"  {ch}: run the tuning stage first")
            continue
        feats = _load(_ck(args, ch, "fs_f0.pkl"))["selected"]
        for rep in range(TIMING_REPEATS):
            jobs = [dict(kind="timing", char=ch, frame=frames[ch], tr=splits[ch][0][1], feats=feats, tuner=t,
                         seed=rep, part="repetition", budget=args.budget, cost=1.0,
                         ck=_ck(args, ch, f"timing_{t}_r{rep}.pkl")) for t in args.tuners]
            ok &= run_jobs(jobs, args, logger, f"TIMING {ch}, repetition {rep + 1}",
                           n_workers=args.timing_jobs, keep_order=True)
            all_jobs += jobs
    for ch in args.chars:
        rows = []
        for j in [j for j in all_jobs if j["char"] == ch and os.path.exists(j["ck"])]:
            r = _load(j["ck"])
            fit = [h["seconds"] for h in r["history"] if not h["duplicate"]]
            cv = _ck(args, ch, f"cv_{j['tuner']}_s{j['seed'] if j['tuner'] in STOCHASTIC_TUNERS else 0}_f0.pkl")
            rows.append(dict(characteristic=ch, tuner=j["tuner"], repetition=j["seed"] + 1,
                             tune_seconds=r["tune_seconds"], tune_cpu_seconds=r["tune_cpu_seconds"],
                             n_evals=r["n_evals"], trained_settings=len(fit),
                             seconds_per_trained_setting=float(np.mean(fit)),
                             overhead_seconds=r["tune_seconds"] - float(np.sum(fit)),
                             same_result_as_study=(_load(cv)["params"] == r["params"]) if os.path.exists(cv) else None))
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "MouldA", ch, f"{ch}_Timing.csv"), index=False)


# =============================================================================
# STAGE 4 - FINE-TUNING ON MOULDS B, C, D
# =============================================================================
def run_finetune(args, logger):
    os.makedirs(os.path.join(args.out_dir, "FineTune", "checkpoints"), exist_ok=True)
    jobs = []
    for ch in args.chars:
        for md in TARGET_MOULDS:
            if find_data_file(args.data_dir, md, ch) is None:
                continue
            frame, _ = prepare_mould(args.data_dir, md, ch, logger)
            lab, _, _ = split_labelled(frame)
            for t, s in runs_of(args.tuners, args.seeds):
                src = _ck(args, ch, f"deploy_{t}_s{s}.pkl")
                if os.path.exists(src):
                    jobs.append(dict(kind="ft", char=ch, mould=md, tuner=t, seed=s, source=src, frame=frame,
                                     lab=lab, cost=float(lab.sum()),
                                     ck=os.path.join(args.out_dir, "FineTune", "checkpoints",
                                                     f"{ch}_{md}_{t}_s{s}.pkl")))
    if not jobs:
        logger.info("  no deployment runs found, run the tuning stage first")
        return
    run_jobs(jobs, args, logger, "FINE-TUNING")
    assemble_finetune(args.out_dir)


def assemble_finetune(root):
    out = os.path.join(root, "FineTune")
    files = sorted(glob.glob(os.path.join(out, "checkpoints", "*.pkl")))
    if not files:
        return
    rows, wide = [], {}
    for p in files:
        o = _load(p)
        sc = CHAR_META[o["char"]]["scale"]
        case = wide.setdefault((o["char"], o["mould"]), dict(shot=o["shot"], cavity=o["cavity"], time=o["time"],
                                                             y=o["y"] * sc))
        for i, n in enumerate(net_seeds()):
            for method, pred in [("fine-tune", o["pred_ft"][i]), ("scratch", o["pred_sc"][i])]:
                rows.append(dict(characteristic=o["char"], mould=o["mould"], tuner=o["tuner"], seed=o["seed"],
                                 net_seed=n, method=method, rmse=rmse(o["y"], pred) * sc,
                                 bias=float(np.mean(pred - o["y"])) * sc,
                                 lam=o["lam"][i] if method == "fine-tune" else np.nan,
                                 seconds=o["sec_ft"][i] if method == "fine-tune" else np.nan))
                case[f"{'ft' if method == 'fine-tune' else 'sc'}_{o['tuner']}_s{o['seed']}_n{n}"] = pred * sc
    pd.DataFrame(rows).to_csv(os.path.join(out, "FineTune_Networks.csv"), index=False)
    for (ch, md), d in wide.items():
        pd.DataFrame(d).to_csv(os.path.join(out, f"Predictions_{ch}_{md}.csv"), index=False, float_format="%.8g")


# =============================================================================
# STAGE 5 - SUMMARY
# =============================================================================
def tuner_columns(M):
    return M[[t for t in TUNERS if t in M.columns]]


def case_means(N, case_cols):
    """Mean RMSE per case and tuner: average over the network seeds of a run,
    then over the search seeds.  Every tuner, grid search included, counts once."""
    m = N.groupby(case_cols + ["tuner", "seed"])["rmse"].mean()
    return tuner_columns(m.groupby(case_cols + ["tuner"]).mean().unstack("tuner"))


def normalise(M):
    """Divide every case by its mean, so that characteristics with different units
    can be combined (ranks within a case do not change)."""
    return M.div(M.mean(axis=1), axis=0)


def pairwise_wilcoxon(M, scope):
    rows = []
    for a, b in itertools.combinations(M.columns, 2):
        w = wilcoxon_rank_biserial(M[a].values, M[b].values)
        rows.append(dict(scope=scope, a=TUNER_LABEL[a], b=TUNER_LABEL[b], n=w["n"], W=w["statistic"],
                         p=w["p_value"], r_rb=w["r_rb"], effect=effect_label(w["r_rb"]),
                         lower_error=TUNER_LABEL[a] if w["r_rb"] < 0 else TUNER_LABEL[b]))
    df = pd.DataFrame(rows)
    df["p_holm"], df["significant"] = holm(df["p"].values, ALPHA)
    return df


def friedman_row(M, scope):
    fr = friedman_nemenyi(M.values, [TUNER_LABEL[t] for t in M.columns])
    if fr is None:
        return None
    return dict(scope=scope, n_cases=fr["n_blocks"], chi2=fr["statistic"], p=fr["p_value"],
                CD=fr["critical_difference"],
                **{f"rank_{l}": r for l, r in zip(fr["labels"], fr["mean_ranks"])})


def rank_stability(N, case_cols, scope):
    """Mean ranks calculated for every network seed on its own: how much does the
    ranking depend on the seed?"""
    rows = []
    for n, g in N.groupby("net_seed"):
        r = case_means(g, case_cols).rank(axis=1).mean()
        rows += [dict(scope=scope, net_seed=n, tuner=TUNER_LABEL[t], mean_rank=v,
                      best=v == r.min(), last=v == r.max()) for t, v in r.items()]
    return pd.DataFrame(rows)


def variance_sources(N, case_cols, scope):
    """Typical spread of the RMSE from each source, in % of the mean RMSE."""
    run = N.groupby(case_cols + ["tuner", "seed"])["rmse"]
    m = run.mean()
    M = case_means(N, case_cols)
    rel = lambda sd, mean: float((100 * sd / mean).mean())  # noqa: E731
    st = m[m.index.get_level_values("tuner").isin(STOCHASTIC_TUNERS)].groupby(case_cols + ["tuner"])
    net = 100 * run.std(ddof=1) / m
    spread = 100 * (run.max() / run.min() - 1)
    return dict(scope=scope, sd_network_seeds=float(net.mean()), max_range_network_seeds=float(spread.max()),
                sd_search_seeds=rel(st.std(ddof=1), st.mean()),
                sd_tuners=float(100 * M.mean().std(ddof=1) / M.values.mean()),
                range_tuners=float(100 * (M.mean().max() / M.mean().min() - 1)),
                sd_cases=float(100 * M.mean(axis=1).std(ddof=1) / M.values.mean()))


def shot_errors(D, prefix, y_col, scale):
    """Mean squared error per shot and tuner, averaged over the networks and search seeds."""
    cols = {}
    for t in TUNERS:
        pc = [c for c in D.columns if c.startswith(f"{prefix}_{t}_s")]
        if pc:
            se = ((D[pc].values - D[[y_col]].values) * scale) ** 2
            by_seed = pd.DataFrame(se.T).groupby([c.split("_")[2] for c in pc]).mean().mean().values
            cols[t] = by_seed
    shot = D["__shot"] if "__shot" in D.columns else D["shot"]
    return pd.DataFrame(cols).groupby(shot.astype(str).values).mean()


def averaged_networks(D, prefix, y_col, scale):
    """Error of single networks against the error of their averaged prediction
    (the ten network seeds of one search), mean over the search seeds."""
    rows = []
    for t in TUNERS:
        cols = pd.Series([c for c in D.columns if c.startswith(f"{prefix}_{t}_s")], dtype=object)
        if len(cols):
            v = [(np.mean([rmse(D[y_col], D[c]) for c in g]), rmse(D[y_col], D[list(g)].mean(axis=1)))
                 for _, g in cols.groupby(cols.str.split("_").str[2])]
            single, mean = np.mean(v, axis=0) * scale
            rows.append(dict(tuner=TUNER_LABEL[t], rmse_single=single, rmse_averaged=mean,
                             gain_pct=100 * (1 - mean / single)))
    return pd.DataFrame(rows)


def hyperparameter_importance(E):
    """Permutation importance (shares) of a random forest fitted to all distinct
    evaluations of all tuners; the RMSE is expressed relative to its fold median."""
    feats = ["hp_hidden_units", "hp_n_grid", "hp_lr", "hp_weight_decay", "hp_grid_update_epoch"]
    rows, grid = [], []
    for ch, e in E[~E.duplicate].groupby("characteristic"):
        e = e.assign(z=e.rmse / e.groupby("fold").rmse.transform("median"),
                     above=100 * (e.rmse / e.groupby("fold").rmse.transform("min") - 1))
        e = e[e.z < 10]
        Xh = e[feats].copy()
        Xh["hp_lr"], Xh["hp_weight_decay"] = np.log10(Xh.hp_lr), np.log10(Xh.hp_weight_decay)
        rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=RANDOM_STATE).fit(Xh.values, e.z.values)
        imp = np.clip(permutation_importance(rf, Xh.values, e.z.values, n_repeats=20,
                                             random_state=RANDOM_STATE).importances_mean, 0, None)
        imp = imp / max(imp.sum(), 1e-12)
        for f, v in zip(feats, imp):
            rho, p = sp_stats.spearmanr(Xh[f].values, e.z.values)
            rows.append(dict(characteristic=ch, hyperparameter=f[3:], share=float(v), spearman_rho=float(rho),
                             n_evaluations=len(e)))
        grid += [dict(characteristic=ch, n_grid=g, median_rmse_above_fold_best_pct=float(v.median()), n=len(v))
                 for g, v in e.groupby("hp_n_grid").above]
    return pd.DataFrame(rows), pd.DataFrame(grid)


def rmse_by_budget(I):
    """Inner and test RMSE of the incumbent after b evaluations."""
    rows = []
    for key, g in I.sort_values("eval").groupby(["characteristic", "tuner", "seed", "fold"]):
        for b in ANYTIME_BUDGETS:
            r = g[g["eval"] <= b].iloc[-1]
            rows.append(dict(zip(["characteristic", "tuner", "seed", "fold"], key), budget=b,
                             inner_rmse=r.inner_rmse, rmse=r.test_rmse))
    return pd.DataFrame(rows)


# =============================================================================
# FIGURES  (double column, 174 mm; colour-blind safe, readable in grey)
# =============================================================================
WIDTH_IN = 174 / 25.4
TUNER_COLORS = {"grid": "#000000", "pso": "#0072B2", "gwo": "#D55E00", "skf": "#009E73", "bo": "#CC79A7"}
TUNER_MARKERS = {"grid": "s", "pso": "^", "gwo": "D", "skf": "o", "bo": "v"}
GREYS = ["0.15", "0.50", "0.80"]
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9, "lines.markersize": 3.5, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.top": True,
    "ytick.right": True, "axes.grid": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save_fig(fig, folder, stem):
    fig.savefig(os.path.join(folder, f"{stem}.pdf"))
    fig.savefig(os.path.join(folder, f"{stem}.png"), dpi=600)
    plt.close(fig)


def panel_title(ax, i, text):
    ax.annotate("abcdef"[i], (0, 1), (0, 4), xycoords="axes fraction", textcoords="offset points", fontweight="bold")
    ax.annotate(text, (0, 1), (9, 4), xycoords="axes fraction", textcoords="offset points")


def ylab(ch, what="RMSE"):
    return f"{what} ({CHAR_META[ch]['report_unit']})"


def tuner_handles(tuners, line=False):
    return [Line2D([], [], color=TUNER_COLORS[t], marker=TUNER_MARKERS[t], ls="-" if line else "none",
                   label=TUNER_LABEL[t]) for t in tuners]


def _offsets(tuners, width=0.7):
    return dict(zip(tuners, np.linspace(-width / 2, width / 2, len(tuners))))


def fig_workflow(D, folder):
    """Fig. 1: plain block diagram of the study."""
    fig = plt.figure(figsize=(WIDTH_IN, 78 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])                       # data units = millimetres
    ax.set_xlim(-0.5, 174.5)
    ax.set_ylim(-0.5, 77.5)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="white"):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="black", lw=0.7))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(x + w / 2, y + h - 7.2, "\n".join(lines), ha="center", va="top", fontsize=7, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black",
                                                            shrinkA=0, shrinkB=0, mutation_scale=7))
    a = D[D.mould == SOURCE_MOULD].set_index("characteristic")["shots"]
    b = D[D.mould != SOURCE_MOULD].groupby("characteristic")["shots"].agg(["min", "max"])
    order = [c for c in CHARACTERISTICS if c in a.index]
    box(0, 53, 52, 24, "Production data, mould A",
        [f"{CHAR_META[c]['label'].lower()}: {a[c]} shots" for c in order] + ["four parts per shot"])
    box(61, 53, 52, 24, "Signal selection", ["variance filter", "correlation filter", "permutation importance (KAN)"])
    box(122, 53, 52, 24, "Search space of the KAN",
        ["hidden units, grid intervals,", "learning rate, weight decay,", "grid update epoch"])
    ax.add_patch(Rectangle((0, 26), 174, 20, fc="0.94", ec="black", lw=0.7))
    ax.text(87, 43.8, f"Tuning in a nested, shot-grouped cross-validation ({len(grid_configs())} evaluations per tuner)",
            ha="center", va="top", fontsize=8, fontweight="bold")
    for i, t in enumerate(["Grid search", "Particle swarm\noptimisation", "Grey wolf\noptimiser",
                           "Simulated\nKalman filter", "Bayesian\noptimisation"]):
        ax.add_patch(Rectangle((3 + 34.2 * i, 28), 31.2, 10.5, fc="white", ec="black", lw=0.5))
        ax.text(3 + 34.2 * i + 15.6, 33.25, t, ha="center", va="center", fontsize=7, linespacing=1.15)
    box(0, 0, 52, 19, "Final networks", [f"{N_NET_SEEDS} network seeds per setting", "early stopping split by shot",
                                         "test on unseen shots of mould A"])
    box(61, 0, 52, 19, "Fine-tuning, moulds B, C and D",
        [f"{int(b['min'].min())} to {int(b['max'].max())} shots per dataset" if len(b) else "",
         f"first {100 * LABEL_FRACTION:.0f} % of the shots labelled", f"last {100 * (1 - LABEL_FRACTION):.0f} % tested"])
    box(122, 0, 52, 19, "Comparison of the tuners", ["prediction error and ranks", "tuning time", "setup effort"])
    for x in (52, 113):
        arrow(x, 65, x + 9, 65)
        arrow(x, 9.5, x + 9, 9.5)
    arrow(148, 53, 148, 46)
    arrow(26, 26, 26, 19)
    save_fig(fig, folder, "Fig1_Workflow")


def fig_folds(N, folder):
    """Fig. 2: RMSE on the outer folds; marker = mean, bar = standard deviation
    over all networks of a tuner."""
    chars = [c for c in CHARACTERISTICS if c in set(N.characteristic)]
    fig, axes = plt.subplots(1, len(chars), figsize=(WIDTH_IN, 2.35), squeeze=False)
    tuners = [t for t in TUNERS if t in set(N.tuner)]
    off = _offsets(tuners)
    for i, (ax, ch) in enumerate(zip(axes[0], chars)):
        for (t, f), g in N[N.characteristic == ch].groupby(["tuner", "fold"])["rmse"]:
            ax.plot([f + off[t]] * 2, [g.mean() - g.std(), g.mean() + g.std()], color=TUNER_COLORS[t], lw=0.7)
            ax.plot(f + off[t], g.mean(), TUNER_MARKERS[t], color=TUNER_COLORS[t])
        ax.set_xticks(sorted(set(N.fold)))
        for f in sorted(set(N.fold))[:-1]:
            ax.axvline(f + 0.5, color="0.75", lw=0.5, ls=":")
        ax.set_xlabel("Outer fold")
        ax.set_ylabel(ylab(ch))
        panel_title(ax, i, CHAR_META[ch]["label"])
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles=tuner_handles(tuners), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.02))
    save_fig(fig, folder, "Fig2_OuterFolds")


def fig_budget(B, folder):
    """Fig. 3: change of the RMSE with the number of evaluations."""
    chars = [c for c in CHARACTERISTICS if c in set(B.characteristic)]
    fig, axes = plt.subplots(1, len(chars), figsize=(WIDTH_IN, 2.35), squeeze=False, sharey=True)
    tuners = [t for t in TUNERS if t in set(B.tuner)]
    for i, (ax, ch) in enumerate(zip(axes[0], chars)):
        m = B[B.characteristic == ch].groupby(["tuner", "seed", "budget"])[["inner_rmse", "rmse"]].mean()
        m = m.groupby(["tuner", "budget"]).mean()
        test, inner = m["rmse"].unstack("tuner")[tuners], m["inner_rmse"].unstack("tuner")[tuners]
        rel = lambda v, ref: 100 * (v / ref - 1)  # noqa: E731
        for t in tuners:
            ax.plot(test.index, rel(test[t], test.iloc[0].mean()), marker=TUNER_MARKERS[t], color=TUNER_COLORS[t],
                    lw=0.6, ms=3)
        ax.plot(test.index, rel(test.mean(axis=1), test.iloc[0].mean()), color="black", lw=1.8)
        ax.plot(inner.index, rel(inner.mean(axis=1), inner.iloc[0].mean()), color="black", lw=1.2, ls="--")
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xticks([b for b in test.index if b != 12])
        ax.set_xlabel("Number of evaluations")
        panel_title(ax, i, CHAR_META[ch]["label"])
    axes[0][0].set_ylabel("Change in RMSE (%)")
    fig.tight_layout(w_pad=0.8)
    h = tuner_handles(tuners, True) + [Line2D([], [], color="black", lw=1.8, label="Unseen shots, mean"),
                                       Line2D([], [], color="black", lw=1.2, ls="--", label="Validation, mean")]
    fig.legend(handles=h, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.02), columnspacing=1.2)
    save_fig(fig, folder, "Fig3_Evaluations")


def fig_time(T, folder):
    """Fig. 4: clean tuning time; bar = mean, circles = single repetitions."""
    chars = [c for c in CHARACTERISTICS if c in set(T.characteristic)]
    fig, axes = plt.subplots(1, len(chars), figsize=(WIDTH_IN, 2.0), squeeze=False)
    tuners = [t for t in TUNERS if t in set(T.tuner)]
    for i, (ax, ch) in enumerate(zip(axes[0], chars)):
        for x, t in enumerate(tuners):
            v = T[(T.characteristic == ch) & (T.tuner == t)].tune_seconds.values / 60
            ax.bar(x, v.mean(), width=0.62, fc="0.82", ec="black", lw=0.6)
            ax.plot(x + np.linspace(-0.15, 0.15, len(v)), v, "o", mfc="white", mec="black", mew=0.6, ms=3)
        ax.set_xticks(range(len(tuners)))
        ax.set_xticklabels([TUNER_LABEL[t] for t in tuners])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, None)
        ax.set_ylabel("Tuning time (min)")
        panel_title(ax, i, CHAR_META[ch]["label"])
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, folder, "Fig4_TuningTime")


def fig_hyperparameters(H, G, folder):
    """Fig. 5: importance of the hyperparameters and effect of the grid intervals."""
    names = {"n_grid": "Grid intervals", "lr": "Learning rate", "grid_update_epoch": "Grid update epoch",
             "hidden_units": "Hidden units", "weight_decay": "Weight decay"}
    chars = [c for c in CHARACTERISTICS if c in set(H.characteristic)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    order = H.groupby("hyperparameter").share.mean().sort_values().index
    h = 0.8 / len(chars)
    for j, ch in enumerate(chars):
        v = H[H.characteristic == ch].set_index("hyperparameter").share[order] * 100
        a.barh(np.arange(len(order)) + (len(chars) / 2 - 0.5 - j) * h, v, h, fc=GREYS[j], ec="black", lw=0.5,
               label=CHAR_META[ch]["label"])
        g = G[G.characteristic == ch]
        b.plot(g.n_grid, g.median_rmse_above_fold_best_pct, color="black", ls=["-", "--", ":"][j],
               marker=["o", "s", "^"][j], mfc=GREYS[j], mew=0.6, label=CHAR_META[ch]["label"])
    a.set_yticks(range(len(order)))
    a.set_yticklabels([names[o] for o in order])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Share of importance (%)")
    b.set_xlabel("Grid intervals")
    b.set_ylabel("RMSE above fold optimum (%)")
    b.set_ylim(0, 1.3 * b.get_ylim()[1])
    b.set_xticks(range(int(G.n_grid.min()), int(G.n_grid.max()) + 1))
    a.legend(loc="lower right")
    b.legend(loc="upper left")
    panel_title(a, 0, "Importance")
    panel_title(b, 1, "Effect of the grid intervals")
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, folder, "Fig5_Hyperparameters")


def fig_ranks(RA, RF, SA, SF, folder):
    """Fig. 6: mean ranks on mould A (filled) and after fine-tuning (open),
    calculated from the RMSE averaged over the network seeds; small grey dots:
    the same ranks calculated for every network seed on its own."""
    scopes = [s for s in CHARACTERISTICS + ["all"] if s in RA]
    tuners = [t for t in TUNERS if TUNER_LABEL[t] in RA[scopes[0]].index]
    fig, axes = plt.subplots(1, len(scopes), figsize=(WIDTH_IN, 2.1), squeeze=False, sharey=True)
    for i, (ax, sc) in enumerate(zip(axes[0], scopes)):
        for k, (R, S, mfc, dy) in enumerate([(RA, SA, "black", 0.16), (RF, SF, "white", -0.16)]):
            if sc not in R:
                continue
            for y, t in enumerate(tuners[::-1]):
                l = TUNER_LABEL[t]
                v = S[(S.scope == sc) & (S.tuner == l)].mean_rank
                ax.plot(v, [y + dy] * len(v), ".", color="0.65", ms=3, mew=0, zorder=1)
                ax.plot(R[sc][l], y + dy, "os"[k], mfc=mfc, mec="black", mew=0.7, ms=4, zorder=2)
        ax.set_yticks(range(len(tuners)))
        ax.set_yticklabels([TUNER_LABEL[t] for t in tuners[::-1]])
        ax.set_xlim(0.8, len(tuners) + 0.2)
        ax.set_xticks(range(1, len(tuners) + 1))
        ax.set_ylim(-0.6, len(tuners) - 0.4)
        ax.set_xlabel("Mean rank (1 = best)")
        panel_title(ax, i, "All" if sc == "all" else CHAR_META[sc]["label"])
    fig.tight_layout(w_pad=0.6)
    h = [Line2D([], [], marker="o", ls="none", mfc="black", mec="black", ms=4, label="Mould A"),
         Line2D([], [], marker="s", ls="none", mfc="white", mec="black", ms=4, label="After fine-tuning"),
         Line2D([], [], marker=".", ls="none", color="0.65", mew=0, ms=4, label="Single network seeds")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.02))
    save_fig(fig, folder, "Fig6_Ranks")


def fig_finetune(F, D, folder):
    """Fig. 7: RMSE after fine-tuning; bar = standard deviation over all networks,
    dashed line = error of the mean of the labelled parts."""
    chars = [c for c in CHARACTERISTICS if c in set(F.characteristic)]
    fig, axes = plt.subplots(1, len(chars), figsize=(WIDTH_IN, 2.35), squeeze=False)
    tuners = [t for t in TUNERS if t in set(F.tuner)]
    off = _offsets(tuners, 0.62)
    for i, (ax, ch) in enumerate(zip(axes[0], chars)):
        f = F[F.characteristic == ch]
        moulds = sorted(set(f.mould))
        for x, md in enumerate(moulds):
            for t in tuners:
                v = f[(f.mould == md) & (f.tuner == t)].rmse
                ax.plot([x + off[t]] * 2, [v.mean() - v.std(), v.mean() + v.std()], color=TUNER_COLORS[t], lw=0.7)
                ax.plot(x + off[t], v.mean(), TUNER_MARKERS[t], color=TUNER_COLORS[t])
            ref = D[(D.characteristic == ch) & (D.mould == md)].rmse_label_mean.iloc[0]
            ax.plot([x - 0.42, x + 0.42], [ref, ref], color="black", lw=0.9, ls="--")
        ax.set_xticks(range(len(moulds)))
        ax.set_xticklabels([f"Mould {m}" for m in moulds])
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylab(ch))
        panel_title(ax, i, CHAR_META[ch]["label"])
    fig.tight_layout(w_pad=1.2)
    h = tuner_handles(tuners) + [Line2D([], [], color="black", lw=0.9, ls="--", label="Mean of the labelled parts")]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.02))
    save_fig(fig, folder, "Fig7_FineTuning")


# =============================================================================
# REPORT
# =============================================================================
def summarise_all(root, selected, logger):
    out = os.path.join(root, "Summary")
    figs = os.path.join(out, "Figures")
    os.makedirs(figs, exist_ok=True)
    L = []
    A = L.append

    def table(df, name):
        df.to_csv(os.path.join(out, f"Table_{name}.csv"), index=False)

    def ranks_line(r):
        rk = sorted(((k[5:], v) for k, v in r.items() if k.startswith("rank_")), key=lambda kv: kv[1])
        return "  <  ".join(f"{k} {v:.2f}" for k, v in rk)

    def tests(M_by_scope, S_by_scope, stem):
        """Friedman on cases, Wilcoxon on the pooled cases, both also on single shots."""
        fr = [friedman_row(M, sc) for sc, M in M_by_scope.items()]
        fs = [friedman_row(S, f"{sc}, shots") for sc, S in S_by_scope.items()]
        F_ = pd.DataFrame([r for r in fr + fs if r])
        W_ = pairwise_wilcoxon(M_by_scope["all"], "all") if "all" in M_by_scope else pd.DataFrame()
        WS = pd.concat([pairwise_wilcoxon(S, sc) for sc, S in S_by_scope.items()], ignore_index=True)
        table(F_, f"{stem}_Friedman")
        table(W_, f"{stem}_Wilcoxon_Cases")
        table(WS, f"{stem}_Wilcoxon_Shots")
        A("\n  Mean ranks (every tuner once per case) and Friedman test")
        for r in [r for r in fr if r]:
            A(f"    {r['scope']:<10} n = {r['n_cases']:<3} p = {_fmt_p(r['p']):<7} CD = {r['CD']:.2f}   {ranks_line(r)}")
        if len(W_):
            A(f"  Wilcoxon on the pooled cases: {int(W_.significant.sum())} of {len(W_)} pairs significant after "
              f"Holm's correction, smallest corrected p = {_fmt_p(W_.p_holm.min())}")
        A("  Tests on single shots (Holm within each dataset)")
        for sc, S in S_by_scope.items():
            w = WS[WS.scope == sc]
            sig = "; ".join(f"{r.lower_error} better in {r.a}-{r.b} (p = {_fmt_p(r.p_holm)}, r = {r.r_rb:+.2f})"
                            for r in w[w.significant].itertuples())
            A(f"    {sc:<14} {len(S)} shots: {int(w.significant.sum())} of {len(w)} pairs significant"
              + (f": {sig}" if sig else ""))
        A(f"    in total {int(WS.significant.sum())} of {len(WS)} pairs")
        return {r["scope"]: pd.Series({k[5:]: v for k, v in r.items() if k.startswith("rank_")}) for r in fr if r}

    def stability(S, stem):
        T_ = (S.groupby(["scope", "tuner"]).agg(mean=("mean_rank", "mean"), lowest=("mean_rank", "min"),
                                                highest=("mean_rank", "max"), seeds_best=("best", "sum"),
                                                seeds_last=("last", "sum")).reset_index())
        table(T_, f"{stem}_RankStability")
        A(f"  Ranks calculated for each of the {S.net_seed.nunique()} network seeds on its own ({S.scope.iloc[-1]})")
        for r in T_[T_.scope == S.scope.iloc[-1]].sort_values("mean").itertuples():
            A(f"    {r.tuner:<5} mean rank {r.lowest:.2f} to {r.highest:.2f}, best with {r.seeds_best} and last with "
              f"{r.seeds_last} seeds")

    A("=" * 79)
    A(f"{STUDY_VERSION}: COMPARISON OF THE TUNERS{'   *** QUICK MODE, NOT FOR RESULTS ***' if QUICK else ''}")
    A("=" * 79)
    D = pd.read_csv(os.path.join(out, "Table_Data.csv"))
    A("\n1. DATA")
    for r in D.itertuples():
        ft = "" if r.mould == SOURCE_MOULD else (f"; {int(r.label_shots)} labelled and {int(r.test_shots)} test shots, "
                                                 f"shift {r.shift_in_sd:+.2f} SD")
        A(f"  {r.characteristic:<10}{r.mould}: {r.parts} parts, {r.shots} shots, {r.mean:.5g} ± {r.sd:.3g} {r.unit}{ft}")
    fig_workflow(D, figs)

    chars = [c for c in selected if os.path.exists(os.path.join(root, "MouldA", c, f"{c}_Runs.csv"))]
    if not chars:
        logger.info("  no complete results of mould A, summary stopped")
        return
    rd = lambda n: pd.concat([pd.read_csv(p) for c in chars for p in  # noqa: E731
                              [os.path.join(root, "MouldA", c, f"{c}_{n}.csv")] if os.path.exists(p)],
                             ignore_index=True)
    R, N, I, E, PR = rd("Runs"), rd("Networks"), rd("Incumbents"), rd("Evaluations"), rd("PooledRMSE")
    setup = setup_effort()
    table(setup, "SetupEffort")

    # ── mould A ───────────────────────────────────────────────────────────
    A("\n2. MOULD A: ERROR ON UNSEEN SHOTS")
    rows = []
    for (ch, t), g in PR.groupby(["characteristic", "tuner"]):
        r = R[(R.characteristic == ch) & (R.tuner == t)]
        by_seed = g.groupby("seed").rmse.mean()
        rows.append(dict(characteristic=ch, tuner=TUNER_LABEL[t], rmse=by_seed.mean(),
                         sd_network_seeds=g.groupby("seed").rmse.std(ddof=1).mean(),
                         sd_search_seeds=by_seed.std(ddof=1) if len(by_seed) > 1 else np.nan,
                         rmse_min=g.rmse.min(), rmse_max=g.rmse.max(), overtuning_pct=r.overtuning_pct.mean(),
                         share_overtuned=(r.overtuning_pct > 0).mean(),
                         test_validation_gap_pct=r.test_validation_gap_pct.mean(),
                         evals_to_1pct_median=r.evals_to_1pct.median(), evals_to_1pct_max=r.evals_to_1pct.max(),
                         duplicates_mean=r.n_duplicates.mean()))
    TA = pd.DataFrame(rows)
    TA["order"] = TA.characteristic.map(CHARACTERISTICS.index) * 10 + TA.tuner.map(list(TUNER_LABEL.values()).index)
    TA = TA.sort_values("order").drop(columns="order")
    ref = TA[TA.tuner == "Grid"].set_index("characteristic").rmse
    TA.insert(3, "change_to_grid_pct", 100 * (TA.rmse / TA.characteristic.map(ref) - 1))
    table(TA, "A_Tuners")
    A(f"  {'':<16}{'RMSE':>9}{'SD net':>8}{'SD search':>10}{'vs grid':>9}{'overtuning':>12}{'test-val.':>11}"
      f"{'to 1 %':>8}{'(max)':>7}")
    for r in TA.itertuples():
        A(f"  {r.characteristic:<10}{r.tuner:<6}{r.rmse:>9.5g}{r.sd_network_seeds:>8.3g}{r.sd_search_seeds:>10.3g}"
          f"{r.change_to_grid_pct:>8.1f}%{r.overtuning_pct:>11.1f}%{r.test_validation_gap_pct:>10.1f}%"
          f"{r.evals_to_1pct_median:>8.0f}{r.evals_to_1pct_max:>7.0f}")

    M = {ch: case_means(N[N.characteristic == ch], ["fold"]) for ch in chars}
    if len(chars) > 1:
        M["all"] = pd.concat([normalise(M[c]) for c in chars], keys=chars)
    pd.concat({k: v for k, v in M.items() if k != "all"}, names=["characteristic"]).to_csv(
        os.path.join(out, "Cases_A.csv"))
    S = {ch: shot_errors(pd.read_csv(os.path.join(root, "MouldA", ch, f"{ch}_Predictions.csv")), "pred", "__y",
                         CHAR_META[ch]["scale"]) for ch in chars}
    RA = tests(M, S, "A")
    N_all = N.assign(rmse=N.rmse / N.groupby(["characteristic", "fold"]).rmse.transform("mean"))
    stab = [rank_stability(N[N.characteristic == ch], ["fold"], ch) for ch in chars]
    if len(chars) > 1:
        stab.append(rank_stability(N_all, ["characteristic", "fold"], "all"))
    SA = pd.concat(stab, ignore_index=True)
    stability(SA, "A")
    VS = [dict(stage="mould A", **variance_sources(N[N.characteristic == ch], ["fold"], ch)) for ch in chars]
    U = N.groupby("characteristic").agg(median_epochs=("epochs_run", "median"), max_epochs=("epochs_run", "max"),
                                        share_grid_updated=("grid_updated", "mean")).reset_index()
    table(U, "A_Training")
    A("  Training length: " + "; ".join(f"{r.characteristic} median {r.median_epochs:.0f}, max {r.max_epochs} epochs, "
                                        f"grid updated in {100 * r.share_grid_updated:.0f} %" for r in U.itertuples()))

    # ── evaluations ───────────────────────────────────────────────────────
    B = rmse_by_budget(I)
    bm = B.groupby(["characteristic", "tuner", "seed", "budget"])[["inner_rmse", "rmse"]].mean()
    bm = bm.groupby(["characteristic", "tuner", "budget"]).mean()
    table(bm.reset_index(), "A_Evaluations")
    A("\n3. LONGER SEARCH (mean over the tuners, change between the first and the last budget)")
    for ch in chars:
        c = bm.loc[ch].groupby("budget").mean()
        A(f"  {ch:<10} validation {100 * (c.inner_rmse.iloc[-1] / c.inner_rmse.iloc[0] - 1):+.1f} %, unseen shots "
          f"{100 * (c.rmse.iloc[-1] / c.rmse.iloc[0] - 1):+.1f} %  ({c.index[0]} to {c.index[-1]} evaluations)")

    # ── time ──────────────────────────────────────────────────────────────
    if any(os.path.exists(os.path.join(root, "MouldA", c, f"{c}_Timing.csv")) for c in chars):
        T = rd("Timing")
        TT = (T.groupby(["characteristic", "tuner"]).agg(
            minutes_mean=("tune_seconds", lambda v: v.mean() / 60), minutes_min=("tune_seconds", lambda v: v.min() / 60),
            minutes_max=("tune_seconds", lambda v: v.max() / 60), trained_settings=("trained_settings", "mean"),
            seconds_per_trained_setting=("seconds_per_trained_setting", "mean"),
            overhead_seconds=("overhead_seconds", "mean")).reset_index())
        piv = T.pivot_table(index=["characteristic", "repetition"], columns="tuner", values="tune_seconds")
        TT["repetitions_fastest"] = [int((piv.loc[r.characteristic].idxmin(axis=1) == r.tuner).sum()) for r in TT.itertuples()]
        TT["repetitions_slowest"] = [int((piv.loc[r.characteristic].idxmax(axis=1) == r.tuner).sum()) for r in TT.itertuples()]
        TT = TT.sort_values(["characteristic", "tuner"], key=lambda v: v.map((CHARACTERISTICS + TUNERS).index))
        TT["tuner"] = TT.tuner.map(TUNER_LABEL)
        table(TT, "A_Timing")
        A(f"\n4. TUNING TIME (outer fold 1, {T.repetition.nunique()} repetitions, one CPU thread per search)")
        for r in TT.itertuples():
            A(f"  {r.characteristic:<10}{r.tuner:<5}{r.minutes_mean:8.1f} min ({r.minutes_min:.1f} to {r.minutes_max:.1f}), "
              f"{r.trained_settings:.0f} settings trained, {r.seconds_per_trained_setting:.2f} s each, "
              f"fastest {r.repetitions_fastest}x, slowest {r.repetitions_slowest}x")
        bad = T[T.same_result_as_study == False]  # noqa: E712
        A("  every timing run found the same setting as the study" if bad.empty else
          f"  WARNING: {len(bad)} timing runs found another setting than the study")
        fig_time(T, figs)

    H, G = hyperparameter_importance(E)
    table(H, "A_HyperparameterImportance")
    table(G, "A_GridIntervals")
    A("\n5. HYPERPARAMETERS (share of the permutation importance)")
    for ch in chars:
        h = H[H.characteristic == ch].sort_values("share", ascending=False)
        A(f"  {ch:<10} " + ", ".join(f"{r.hyperparameter} {100 * r.share:.0f} %" for r in h.itertuples()))
    fig_folds(N, figs)
    fig_budget(B, figs)
    fig_hyperparameters(H, G, figs)

    # ── fine-tuning ───────────────────────────────────────────────────────
    ftp = os.path.join(root, "FineTune", "FineTune_Networks.csv")
    RF, SF = {}, pd.DataFrame(columns=["scope", "tuner", "mean_rank"])
    if os.path.exists(ftp):
        FA = pd.read_csv(ftp)
        FA = FA[FA.characteristic.isin(chars)]
        F, SC = FA[FA.method == "fine-tune"], FA[FA.method == "scratch"]
        cm, cs = case_means(F, ["characteristic", "mould"]), case_means(SC, ["characteristic", "mould"])
        A("\n6. FINE-TUNING: ERROR ON THE TEST SHOTS OF THE TARGET MOULDS")
        rows = []
        for (ch, md), g in cm.iterrows():
            ref_ = D[(D.characteristic == ch) & (D.mould == md)].rmse_label_mean.iloc[0]
            f = F[(F.characteristic == ch) & (F.mould == md)]
            rows.append(dict(characteristic=ch, mould=md, **{TUNER_LABEL[t]: v for t, v in g.items()},
                             scratch=cs.loc[(ch, md)].mean(), label_mean=ref_,
                             advantage_over_label_mean_pct=100 * (1 - g.mean() / ref_),
                             tuners_worse_than_label_mean=int((g >= ref_).sum()),
                             sd_network_seeds=f.groupby(["tuner", "seed"]).rmse.std(ddof=1).mean()))
            A(f"  {ch:<10}{md}:  " + "  ".join(f"{TUNER_LABEL[t]} {v:.4g}" for t, v in g.items())
              + f"  | scratch {rows[-1]['scratch']:.4g}, mean of labels {ref_:.4g}")
        table(pd.DataFrame(rows), "FT_Results")
        MF = {ch: cm.loc[ch] for ch in chars if ch in cm.index.get_level_values(0)}
        if len(MF) > 1:
            MF["all"] = normalise(cm)
        cm.to_csv(os.path.join(out, "Cases_FT.csv"))
        SFT = {f"{ch} {md}": shot_errors(pd.read_csv(os.path.join(root, "FineTune", f"Predictions_{ch}_{md}.csv")),
                                         "ft", "y", 1.0) for ch, md in cm.index}
        RF = tests(MF, SFT, "FT")
        stab = [rank_stability(F[F.characteristic == ch], ["mould"], ch) for ch in MF if ch != "all"]
        if "all" in MF:
            stab.append(rank_stability(F.assign(rmse=F.rmse / F.groupby(["characteristic", "mould"]).rmse.transform(
                "mean")), ["characteristic", "mould"], "all"))
        SF = pd.concat(stab, ignore_index=True)
        stability(SF, "FT")
        VS += [dict(stage="fine-tuned", **variance_sources(F[F.characteristic == ch], ["mould"], ch))
               for ch in MF if ch != "all"]
        key = ["characteristic", "mould", "tuner", "seed", "net_seed"]
        ratio = F.set_index(key).rmse / SC.set_index(key).rmse
        FS_ = ratio.groupby("characteristic").agg(median_ratio="median", share_fine_tuning_better=lambda v: (v < 1).mean())
        table(FS_.reset_index(), "FT_vs_Scratch")
        A("  Fine-tuning against training from scratch: " + "; ".join(
            f"{c} better in {100 * r.share_fine_tuning_better:.0f} % (median ratio {r.median_ratio:.2f})"
            for c, r in FS_.iterrows()))
        fig_finetune(F, D, figs)
        # agreement of the rankings
        K = []
        if len(chars) > 1:
            K.append(dict(analysis="mould A, characteristics as raters",
                          **kendalls_w(np.vstack([RA[c].rank().values for c in chars]))))
        K.append(dict(analysis="target cases as raters", **kendalls_w(cm.rank(axis=1).values)))
        K = pd.DataFrame(K)
        table(K, "Kendall")
        A("  Kendall's W: " + "; ".join(f"{r.analysis} W = {r.W:.2f}, p = {_fmt_p(r.p_value)}" for r in K.itertuples()))
    fig_ranks(RA, RF, SA, SF, figs)

    # ── averaging the ten networks of a setting ───────────────────────────
    AV = [averaged_networks(pd.read_csv(os.path.join(root, "MouldA", ch, f"{ch}_Predictions.csv")), "pred", "__y",
                            CHAR_META[ch]["scale"]).assign(characteristic=ch, mould=SOURCE_MOULD) for ch in chars]
    for ch in chars:
        for md in TARGET_MOULDS:
            p = os.path.join(root, "FineTune", f"Predictions_{ch}_{md}.csv")
            if os.path.exists(p):
                AV.append(averaged_networks(pd.read_csv(p), "ft", "y", 1.0).assign(characteristic=ch, mould=md))
    AV = pd.concat(AV, ignore_index=True)
    table(AV[["characteristic", "mould", "tuner", "rmse_single", "rmse_averaged", "gain_pct"]], "AveragedNetworks")
    A(f"\n7. MEAN PREDICTION OF THE {N_NET_SEEDS} NETWORKS (lower RMSE than single networks, mean over the tuners)")
    for (ch, md), g in AV.groupby(["characteristic", "mould"], sort=False):
        A(f"  {ch:<10}{md}: {g.rmse_single.mean():.5g} -> {g.rmse_averaged.mean():.5g} "
          f"({100 * (1 - g.rmse_averaged.mean() / g.rmse_single.mean()):.1f} %)")

    V = pd.DataFrame(VS)
    table(V, "VarianceSources")
    A("\n8. WHERE THE SPREAD COMES FROM (standard deviations in % of the mean RMSE)")
    for r in V.itertuples():
        A(f"  {r.stage:<11}{r.scope:<10} network seeds {r.sd_network_seeds:.1f} (largest range {r.max_range_network_seeds:.0f}), "
          f"search seeds {r.sd_search_seeds:.1f}, tuners {r.sd_tuners:.1f} (range {r.range_tuners:.1f}), "
          f"{'folds' if r.stage == 'mould A' else 'moulds'} {r.sd_cases:.1f}")
    A("=" * 79)
    with open(os.path.join(out, "Report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    logger.info("\n".join(L))


# =============================================================================
# MAIN
# =============================================================================
STAGES = ["data", "tune", "timing", "finetune", "summary"]


def supersede_bo(args, logger):
    """Revision 1 searched the grid update epoch of BO between 20 and 100 instead
    of 5 and 50.  All runs of BO are set aside and repeated, and so is the timing
    stage, because its five tuners have to run side by side."""
    n, cks = 0, glob.glob(os.path.join(args.out_dir, "MouldA", "*", "checkpoints", "*.pkl"))
    cks += glob.glob(os.path.join(args.out_dir, "FineTune", "checkpoints", "*.pkl"))
    for p in cks:
        name = os.path.basename(p)
        if "_bo_" in name or name.startswith("timing_"):
            dst = os.path.join(args.out_dir, "superseded_revision1", os.path.relpath(p, args.out_dir))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(p, dst)
            n += 1
    logger.info(f"  {n} results of BO and of the timing stage set aside, they are calculated again")
    if not any("_bo_" not in os.path.basename(p) and "cv_" in p for p in cks):
        logger.info("  no finished runs of the other tuners found in this folder, the complete study is calculated")


def check_folder(args, logger):
    """Finished jobs are skipped on a re-run, so results of another version or
    another setting must never be mixed into the same folder."""
    path = os.path.join(args.out_dir, "study.json")
    now = dict(version=STUDY_VERSION, revision=REVISION, quick=QUICK, budget=args.budget, network_seeds=N_NET_SEEDS)
    if os.path.exists(path):
        with open(path) as fh:
            old = json.load(fh)
        if old == {k: v for k, v in now.items() if k != "revision"}:
            supersede_bo(args, logger)
        elif old != now:
            sys.exit(f"{args.out_dir} holds results of another setting ({old}). Use a new --out-dir.")
    elif glob.glob(os.path.join(args.out_dir, "MouldA", "*", "checkpoints", "*.pkl")):
        sys.exit(f"{args.out_dir} holds results of an older version. Use a new --out-dir.")
    with open(path, "w") as fh:
        json.dump(now, fh, indent=2)


def main():
    global THREADS, N_NET_SEEDS
    ap = argparse.ArgumentParser(description="Comparison of tuners for KANs")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--stage", nargs="+", choices=["all"] + STAGES, default=["all"])
    ap.add_argument("--chars", nargs="+", default=CHARACTERISTICS, choices=CHARACTERISTICS)
    ap.add_argument("--tuners", nargs="+", default=TUNERS, choices=TUNERS)
    ap.add_argument("--seeds", type=int, default=None, help=f"search seeds of the stochastic tuners (default {N_SEEDS})")
    ap.add_argument("--net-seeds", type=int, default=None, help=f"network seeds per setting (default {N_NET_SEEDS})")
    ap.add_argument("--budget", type=int, default=None, help="evaluations per tuner (default 54, the grid size)")
    ap.add_argument("--jobs", type=int, default=0, help="parallel jobs (default: CPU cores - 2)")
    ap.add_argument("--timing-jobs", type=int, default=0,
                    help="parallel jobs of the timing stage (default 5 with at least 8 cores, otherwise 1)")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads per training")
    ap.add_argument("--quick", action="store_true", help="smoke test, not for results")
    args = ap.parse_args()
    if args.quick:
        set_quick()
    stages = STAGES if "all" in args.stage else [s for s in STAGES if s in args.stage]
    args.out_dir = os.path.abspath(args.out_dir or OUT_DIR + ("_quick" if QUICK else ""))
    args.chars = [c for c in CHARACTERISTICS if c in args.chars]
    args.tuners = [t for t in TUNERS if t in args.tuners]
    if len(args.tuners) < 3:
        sys.exit("the comparison needs at least three tuners")
    args.seeds = args.seeds or N_SEEDS
    N_NET_SEEDS = args.net_seeds or N_NET_SEEDS
    if N_NET_SEEDS < 2 or N_NET_SEEDS >= RANDOM_STATE:
        sys.exit("--net-seeds must lie between 2 and 41 (seed 42 belongs to the search)")
    args.budget = args.budget or default_budget()
    cores = os.cpu_count() or 1
    args.jobs = args.jobs or max(1, cores - 2)
    args.timing_jobs = args.timing_jobs or (5 if cores >= 8 else 1)
    THREADS = args.threads
    torch.set_num_threads(THREADS)
    os.makedirs(os.path.join(args.out_dir, "MouldA"), exist_ok=True)
    logger = get_logger(os.path.join(args.out_dir, "logs", f"{'-'.join(stages)}_{time.strftime('%Y%m%d_%H%M%S')}.log"))
    check_folder(args, logger)
    env = environment_info()
    logger.info("=" * 79)
    logger.info(f"{STUDY_VERSION}  stages {stages}, {args.chars}{'  *** QUICK MODE ***' if QUICK else ''}")
    logger.info(f"  output {args.out_dir}\n  {args.budget} evaluations, {args.seeds} search seeds (grid 1), "
                f"{N_NET_SEEDS} network seeds, {args.jobs} parallel jobs on the CPU\n  {env}")
    with open(os.path.join(args.out_dir, "Settings.json"), "w") as fh:
        json.dump(dict(version=STUDY_VERSION, revision=REVISION, environment=env, search_seeds=args.seeds, network_seeds=net_seeds(),
                       search_network_seed=RANDOM_STATE, budget=args.budget, outer_folds=OUTER_FOLDS,
                       inner_folds=INNER_FOLDS, validation_share_of_shots=VAL_SHOT_FRACTION, timing_jobs=args.timing_jobs,
                       label_fraction=LABEL_FRACTION, ft_lambdas=FT_LAMBDAS, ft_epochs=FT_EPOCHS, ft_lr=FT_LR,
                       tuner_settings=TUNER_SETTINGS, space=SPACE, grid=GRID_QUICK if QUICK else GRID,
                       kan_fixed=KAN_FIXED, quick=QUICK), fh, indent=2, default=json_default)
    t0 = time.time()
    if "data" in stages or "summary" in stages:
        data_overview(args, logger)
    if "tune" in stages:
        tune_all(args, logger)
    if "timing" in stages:
        clean_timing(args, logger)
    if "finetune" in stages:
        run_finetune(args, logger)
    if "summary" in stages:
        summarise_all(args.out_dir, args.chars, logger)
    logger.info(f"\nTotal runtime {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
