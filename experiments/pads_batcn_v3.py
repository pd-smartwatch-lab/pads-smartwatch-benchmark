#!/usr/bin/env python3
"""
Paper 3 experiments (version 3 = v2 code + revision stages valpreds, diag, run3, xai3, eff3, summary3): Hybrid Bilateral Attention-Enhanced Temporal Convolutional Network
(HBA-TCN) for Parkinson's disease detection on the PADS smartwatch dataset.

Changes from the pilot run (v1), all decided before this run:
  1. Decision thresholds (binary) / class weights (3-class) are tuned on each fold's VALIDATION subjects
     (never on test subjects) for every model; plain argmax results are also kept for transparency.
  2. Early stopping on the subject-level validation AUC (patience 12, up to 60 epochs) instead of the
     noisy window-level validation loss.
  3. Proposed model fuses the learned bilateral TCN embedding with handcrafted tremor-band, spectral
     and left-right asymmetry features (hybrid branch).  XGBoost added as a second feature baseline.

Stages:
  prepare  -> parse the PADS raw time series once and cache them (.npz)    (unchanged from v1)
  run      -> subject-wise 5-fold cross-validation (resumable)
  analyze  -> tables, figures, statistics, Integrated Gradients, asymmetry analysis, efficiency

Real PADS diagnosis labels are used (0 = healthy control, 1 = Parkinson's disease, 2 = differential diagnosis).
"""
import os, re, glob, json, time, argparse, random, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

VERSION = "v2"
RUNS, TABLES, FIGURES, MODELS = f"runs_{VERSION}", f"tables_{VERSION}", f"figures_{VERSION}", f"models_{VERSION}"

# ----------------------------------------------------------------------------- constants
FS = 100                    # PADS sampling rate (Hz)
WIN = 1024                  # samples per PADS recording segment (10.24 s)
CROP = 48                   # first ~0.5 s removed (smartwatch vibration cue)
T_RAW = WIN - CROP          # 976 samples per window
EXCLUDE_TASKS = {"LiftHold", "PointFinger", "TouchIndex"}   # excluded by the PADS authors' own pipeline
CH = ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"]
WRISTS = ["Left", "Right"]
LABELS = {0: "HC", 1: "PD", 2: "DD"}
COND_TO_LABEL = {"Healthy": 0, "Parkinson's": 1, "Other Movement Disorders": 2, "Essential Tremor": 2,
                 "Multiple Sclerosis": 2, "Atypical Parkinsonism": 2}
CLS_TASKS = {
    "hc_pd": dict(keep=[0, 1], names=["HC", "PD"]),
    "pd_dd": dict(keep=[2, 1], names=["DD", "PD"]),
    "three_class": dict(keep=[0, 1, 2], names=["HC", "PD", "DD"]),
}
TASK_LABEL = {"hc_pd": "PD vs HC", "pd_dd": "PD vs DD", "three_class": "HC vs PD vs DD"}

PROPOSED = "hbatcn"
ABLATIONS = ["abl_no_feats", "abl_feats_only", "abl_no_eca", "abl_meanpool", "abl_no_asym", "abl_early_fusion",
             "abl_left_only", "abl_right_only", "abl_no_task"]
BASELINES = ["cnn1d", "bilstm", "deepconvlstm", "transformer", "cnn_transformer", "rf_features", "xgb_features"]
TREE_MODELS = {"rf_features", "xgb_features"}
MODEL_LABEL = {
    "hbatcn": "HBA-TCN (proposed)",
    "abl_no_feats": "w/o handcrafted branch (BA-TCN)", "abl_feats_only": "Handcrafted branch only (MLP)",
    "abl_no_eca": "w/o channel attention (ECA)", "abl_meanpool": "w/o temporal attention pooling",
    "abl_no_asym": "w/o asymmetry (deep terms + features)", "abl_early_fusion": "Early fusion (12-ch single TCN)",
    "abl_left_only": "Left wrist only", "abl_right_only": "Right wrist only", "abl_no_task": "w/o task embedding",
    "cnn1d": "1D-CNN", "bilstm": "BiLSTM", "deepconvlstm": "DeepConvLSTM", "transformer": "Transformer",
    "cnn_transformer": "CNN-Transformer", "rf_features": "Random Forest (handcrafted)",
    "xgb_features": "XGBoost (handcrafted)",
}

HP = dict(downsample=2, batch_size=128, max_epochs=60, patience=12, lr=1e-3, weight_decay=1e-2,
          label_smoothing=0.05, grad_clip=1.0, channels=64, kernel=5, dilations=[1, 2, 4, 8, 16],
          dropout=0.2, task_emb=16, feat_hidden=64, n_folds=5, val_frac=0.15, aug_scale=0.1,
          aug_jitter=0.02, aug_shift=50, ig_steps=32, bootstrap=2000,
          early_stop_metric="validation subject-level AUC", decision_rule="tuned on validation subjects")

# handcrafted features
FEAT_PER_CH = ["mean", "std", "rms", "skewness", "kurtosis", "dominant_freq", "bp_0.5-3Hz", "bp_3-7Hz",
               "bp_7-12Hz", "spectral_entropy", "tremor_ratio_3-7Hz"]
BANDS = [(0.5, 3), (3, 7), (7, 12)]
NF_W = len(CH) * len(FEAT_PER_CH)          # features per wrist (66)
NF_BIL = len(CH) * len(BANDS) + len(CH)    # asymmetry (18) + left-right correlation (6)


def log(msg):
    print(time.strftime("[%H:%M:%S] "), msg, flush=True)


def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


# ============================================================================ 1. DATA
def find_pads_root(path):
    for dp, dn, _ in os.walk(path):
        if "movement" in dn and ("patients" in dn or "preprocessed" in dn):
            return dp
    raise FileNotFoundError(f"Could not find the PADS folder (with movement/ and patients/) under {path}")


def load_labels(root):
    fl = os.path.join(root, "preprocessed", "file_list.csv")
    if os.path.exists(fl):
        df = pd.read_csv(fl, dtype={"id": str})
    else:
        recs = []
        for p in sorted(glob.glob(os.path.join(root, "patients", "patient_*.json"))):
            with open(p) as f:
                recs.append(json.load(f))
        df = pd.DataFrame(recs)
    df["id"] = df["id"].astype(str).str.zfill(3)
    if "label" not in df.columns:
        df["label"] = df["condition"].map(COND_TO_LABEL)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    keep = [c for c in ["id", "condition", "label", "age", "age_at_diagnosis", "gender", "handedness",
                        "height", "weight"] if c in df.columns]
    return df[keep].set_index("id")


def _read_txt(path):
    a = pd.read_csv(path, header=None)
    if not np.issubdtype(a.dtypes.iloc[0], np.number):
        a = pd.read_csv(path)
    a = a.apply(pd.to_numeric, errors="coerce").dropna().values.astype(np.float32)
    if a.shape[1] == 7:
        a = a[:, 1:]
    if a.shape[1] != 6:
        raise ValueError(f"{path}: expected 6 IMU columns, got {a.shape[1]}")
    return a


FNAME = re.compile(r"^(\d{3})_(.+?)_(LeftWrist|RightWrist)\.txt$")


def prepare(args):
    if os.path.exists(os.path.join(args.out, "pads_windows.npz")) and not args.force:
        log("Cached windows already exist in the output folder - skipping (use --force to rebuild).")
        return
    root = find_pads_root(args.data_root)
    log(f"PADS root: {root}")
    labels = load_labels(root)
    files = glob.glob(os.path.join(root, "movement", "timeseries", "*.txt"))
    log(f"{len(files)} time-series files, {len(labels)} subjects with labels")
    if not files:
        raise FileNotFoundError("No movement/timeseries/*.txt files found - check the download/unzip step.")
    pairs = {}
    for f in files:
        m = FNAME.match(os.path.basename(f))
        if m:
            sid, task, wr = m.groups()
            pairs.setdefault((sid, task), {})[wr] = f
    X, meta, skipped = [], [], 0
    for i, ((sid, task), d) in enumerate(sorted(pairs.items())):
        if task in EXCLUDE_TASKS or sid not in labels.index or len(d) < 2:
            continue
        try:
            L, R = _read_txt(d["LeftWrist"]), _read_txt(d["RightWrist"])
        except Exception as e:
            skipped += 1; print("  skip", sid, task, e); continue
        n = min(len(L), len(R)) // WIN
        if n == 0:
            skipped += 1; continue
        for s in range(n):
            seg = slice(s * WIN + CROP, (s + 1) * WIN)
            X.append(np.stack([L[seg].T, R[seg].T]))
            meta.append((sid, task, task if n == 1 else f"{task}{s + 1}", int(labels.loc[sid, "label"])))
        if i % 500 == 0:
            log(f"  parsed {i}/{len(pairs)} recordings")
    X = np.stack(X).astype(np.float32)
    meta = pd.DataFrame(meta, columns=["subject", "task", "segment", "label"])
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "pads_windows.npz"), X=X)
    meta.to_csv(os.path.join(args.out, "pads_windows_meta.csv"), index=False)
    labels.to_csv(os.path.join(args.out, "pads_subjects.csv"))
    log(f"Saved {X.shape[0]} windows of shape {X.shape[1:]} ({skipped} recordings skipped)")
    print(meta.groupby("label").subject.nunique().rename(index=LABELS).to_string())


def load_cache(out, quick=False):
    X = np.load(os.path.join(out, "pads_windows.npz"))["X"]
    meta = pd.read_csv(os.path.join(out, "pads_windows_meta.csv"), dtype={"subject": str})
    subj = pd.read_csv(os.path.join(out, "pads_subjects.csv"), dtype={"id": str}).set_index("id")
    if quick:
        rng = np.random.RandomState(0)
        keep = []
        for lab, g in meta.groupby("label"):
            s = g.subject.unique(); keep += list(rng.choice(s, min(15, len(s)), replace=False))
        m = meta.subject.isin(keep).values
        X, meta = X[m], meta[m].reset_index(drop=True)
    return X, meta, subj


def task_subset(meta, cls_task):
    keep = CLS_TASKS[cls_task]["keep"]
    m = meta.label.isin(keep).values
    y = meta.label.map({k: i for i, k in enumerate(keep)}).values
    return m, y


def subject_folds(meta_sub, y_sub, n_folds, seed):
    from sklearn.model_selection import StratifiedKFold, train_test_split
    subs = meta_sub.groupby("subject").first().index.values
    ys = pd.Series(y_sub, index=meta_sub.index).groupby(meta_sub.subject).first().loc[subs].values
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for tr, te in skf.split(subs, ys):
        tr_s, va_s = train_test_split(subs[tr], test_size=HP["val_frac"], stratify=ys[tr], random_state=seed)
        folds.append((set(tr_s), set(va_s), set(subs[te])))
    return folds


def downsample(X, f):
    if f <= 1:
        return X
    T = X.shape[-1] // f * f
    return X[..., :T].reshape(*X.shape[:-1], T // f, f).mean(-1)


# ============================================================================ 2. HANDCRAFTED FEATURES
def handcrafted(X, fs):
    """X: (N, 2 wrists, 6 ch, T) -> (N, 156) features: 11 per wrist/channel, 18 asymmetry indices,
    6 left-right correlations."""
    from scipy import signal, stats
    N = len(X)
    f, P = signal.welch(X - X.mean(-1, keepdims=True), fs=fs, nperseg=256, axis=-1)
    bp = [P[..., (f >= a) & (f < b)].sum(-1) for a, b in BANDS]
    tot = P[..., (f >= 0.5) & (f < 20)].sum(-1) + 1e-12
    Pn = P / (P.sum(-1, keepdims=True) + 1e-12)
    per = np.stack([X.mean(-1), X.std(-1), np.sqrt((X ** 2).mean(-1)), stats.skew(X, -1), stats.kurtosis(X, -1),
                    f[P.argmax(-1)], *bp, -(Pn * np.log(Pn + 1e-12)).sum(-1), bp[1] / tot], -1)   # N,2,6,11
    asym = np.stack([np.abs(b[:, 0] - b[:, 1]) / (b[:, 0] + b[:, 1] + 1e-12) for b in bp], -1)    # N,6,3
    Xc = X - X.mean(-1, keepdims=True)
    corr = (Xc[:, 0] * Xc[:, 1]).mean(-1) / (Xc[:, 0].std(-1) * Xc[:, 1].std(-1) + 1e-12)          # N,6
    F = np.concatenate([per.reshape(N, -1), asym.reshape(N, -1), corr], 1)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def feature_names():
    n = [f"{w}_{c}_{k}" for w in WRISTS for c in CH for k in FEAT_PER_CH]
    n += [f"Asym_{c}_bp_{a}-{b}Hz" for c in CH for (a, b) in BANDS]
    n += [f"Corr_LR_{c}" for c in CH]
    return n


def feat_cols(name):
    """Which feature columns a model variant may use."""
    left, right = list(range(NF_W)), list(range(NF_W, 2 * NF_W))
    if name == "abl_left_only":
        return np.array(left)
    if name == "abl_right_only":
        return np.array(right)
    if name == "abl_no_asym":
        return np.array(left + right)
    return np.arange(2 * NF_W + NF_BIL)


def uses_feats(name):
    return (name == PROPOSED or name in ABLATIONS) and name != "abl_no_feats"


def feat_transform(F):
    return np.sign(F) * np.log1p(np.abs(F))


# ============================================================================ 3. MODELS
def build_model(name, n_cls, n_tasks, nf=0):
    import torch
    import torch.nn as nn

    class ECA(nn.Module):                      # efficient channel attention (Wang et al., CVPR 2020)
        def __init__(self, k=3):
            super().__init__(); self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

        def forward(self, x):
            w = self.conv(x.mean(-1, keepdim=True).transpose(1, 2)).transpose(1, 2)
            return x * torch.sigmoid(w)

    class TBlock(nn.Module):                   # dilated residual temporal block
        def __init__(self, cin, cout, k, d, p, eca):
            super().__init__()
            pad = (k - 1) * d // 2
            self.net = nn.Sequential(nn.Conv1d(cin, cout, k, padding=pad, dilation=d), nn.BatchNorm1d(cout),
                                     nn.GELU(), nn.Dropout(p),
                                     nn.Conv1d(cout, cout, k, padding=pad, dilation=d), nn.BatchNorm1d(cout))
            self.att = ECA() if eca else nn.Identity()
            self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
            self.act = nn.GELU()

        def forward(self, x):
            return self.act(self.att(self.net(x)) + self.res(x))

    class TCN(nn.Module):
        def __init__(self, cin, c, eca):
            super().__init__()
            blocks, ci = [], cin
            for d in HP["dilations"]:
                blocks.append(TBlock(ci, c, HP["kernel"], d, HP["dropout"], eca)); ci = c
            self.net = nn.Sequential(*blocks)

        def forward(self, x):
            return self.net(x)

    class AttnPool(nn.Module):                 # temporal attention pooling
        def __init__(self, c):
            super().__init__()
            self.score = nn.Sequential(nn.Conv1d(c, c, 1), nn.Tanh(), nn.Conv1d(c, 1, 1))

        def forward(self, h):
            a = torch.softmax(self.score(h), dim=-1)
            return (h * a).sum(-1), a.squeeze(1)

    class HBATCN(nn.Module):
        """Deep branch: shared-weight TCN per wrist -> bilateral fusion [hL, hR, |hL-hR|, hL*hR] -> ECA ->
        temporal attention pooling.  Handcrafted branch: MLP on tremor/spectral/asymmetry features.
        Both + task embedding -> classifier."""

        def __init__(self, fusion="bfm", eca=True, attn=True, use_task=True, nf=0, deep=True):
            super().__init__()
            c = HP["channels"]; self.fusion = fusion; self.deep = deep; dim = 0
            if deep:
                self.enc = TCN(12 if fusion == "early" else 6, c, eca)
                fin = {"bfm": 4 * c, "noasym": 2 * c}.get(fusion, c)
                self.fuse = nn.Sequential(nn.Conv1d(fin, c, 1), nn.BatchNorm1d(c), nn.GELU(),
                                          ECA() if eca else nn.Identity())
                self.pool = AttnPool(c) if attn else None
                dim += c
            self.fb = nn.Sequential(nn.Dropout(0.1), nn.Linear(nf, HP["feat_hidden"]), nn.GELU(),
                                    nn.Dropout(0.3)) if nf > 0 else None
            dim += HP["feat_hidden"] if nf > 0 else 0
            self.temb = nn.Embedding(n_tasks, HP["task_emb"]) if use_task else None
            dim += HP["task_emb"] if use_task else 0
            self.head = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, n_cls))

        def forward(self, x, task, f=None, return_attn=False):
            parts, a = [], None
            if self.deep:
                L, R = x[:, 0], x[:, 1]
                if self.fusion == "early":
                    h = self.enc(torch.cat([L, R], 1))
                elif self.fusion == "left":
                    h = self.enc(L)
                elif self.fusion == "right":
                    h = self.enc(R)
                else:
                    hL, hR = self.enc(torch.cat([L, R], 0)).chunk(2, 0)    # same weights for both wrists
                    h = torch.cat([hL, hR, (hL - hR).abs(), hL * hR], 1) if self.fusion == "bfm" \
                        else torch.cat([hL, hR], 1)
                h = self.fuse(h)
                if self.pool is not None:
                    v, a = self.pool(h)
                else:
                    v = h.mean(-1)
                parts.append(v)
            if self.fb is not None:
                parts.append(self.fb(f))
            if self.temb is not None:
                parts.append(self.temb(task))
            out = self.head(torch.cat(parts, 1))
            return (out, a) if return_attn else out

    def flat(x):
        return x.reshape(x.shape[0], 12, x.shape[-1])

    class CNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(i, o): return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
            self.f = nn.Sequential(blk(12, 64), blk(64, 128), blk(128, 128), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

        def forward(self, x, task, f=None): return self.h(self.f(flat(x)))

    class BiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AvgPool1d(4)
            self.rnn = nn.LSTM(12, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))

        def forward(self, x, task, f=None):
            z, _ = self.rnn(self.pool(flat(x)).transpose(1, 2))
            return self.h(torch.cat([z.mean(1), z[:, -1]], 1))

    class DeepConvLSTM(nn.Module):             # Ordonez & Roggen (2016)
        def __init__(self):
            super().__init__()
            layers, ci = [], 12
            for _ in range(4):
                layers += [nn.Conv1d(ci, 64, 5, padding=2), nn.ReLU()]; ci = 64
            self.conv = nn.Sequential(*layers, nn.AvgPool1d(2))
            self.rnn = nn.LSTM(64, 128, num_layers=2, batch_first=True, dropout=0.2)
            self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

        def forward(self, x, task, f=None):
            z, _ = self.rnn(self.conv(flat(x)).transpose(1, 2))
            return self.h(z[:, -1])

    class TransformerEnc(nn.Module):
        def __init__(self, patch=16, d=64):
            super().__init__()
            self.emb = nn.Conv1d(12, d, patch, stride=patch)
            self.cls = nn.Parameter(torch.zeros(1, 1, d)); self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True), 2)
            self.h = nn.Linear(d, n_cls)

        def forward(self, x, task, f=None):
            z = self.emb(flat(x)).transpose(1, 2)
            z = torch.cat([self.cls.expand(z.shape[0], -1, -1), z], 1)
            z = self.tr(z + self.pos[:, :z.shape[1]])
            return self.h(z[:, 0])

    class CNNTransformer(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv1d(12, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
                                     nn.Conv1d(64, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU(), nn.MaxPool1d(4))
            self.pos = nn.Parameter(torch.randn(1, 128, d) * 0.02)
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True), 2)
            self.pool = AttnPool(d); self.h = nn.Linear(d, n_cls)

        def forward(self, x, task, f=None):
            z = self.cnn(flat(x)).transpose(1, 2)
            z = self.tr(z + self.pos[:, :z.shape[1]]).transpose(1, 2)
            return self.h(self.pool(z)[0])

    table = {
        "hbatcn": lambda: HBATCN(nf=nf),
        "abl_no_feats": lambda: HBATCN(nf=0),
        "abl_feats_only": lambda: HBATCN(nf=nf, deep=False),
        "abl_no_eca": lambda: HBATCN(eca=False, nf=nf), "abl_meanpool": lambda: HBATCN(attn=False, nf=nf),
        "abl_no_asym": lambda: HBATCN(fusion="noasym", nf=nf), "abl_early_fusion": lambda: HBATCN(fusion="early", nf=nf),
        "abl_left_only": lambda: HBATCN(fusion="left", nf=nf), "abl_right_only": lambda: HBATCN(fusion="right", nf=nf),
        "abl_no_task": lambda: HBATCN(use_task=False, nf=nf),
        "cnn1d": CNN1D, "bilstm": BiLSTM, "deepconvlstm": DeepConvLSTM, "transformer": TransformerEnc,
        "cnn_transformer": CNNTransformer,
    }
    return table[name]()


# ============================================================================ 4. METRICS AND DECISION RULE
def compute_metrics(y, p, pred=None):
    from sklearn import metrics as M
    y = np.asarray(y); p = np.asarray(p)
    pred = p.argmax(1) if pred is None else np.asarray(pred)
    out = dict(accuracy=M.accuracy_score(y, pred), balanced_accuracy=M.balanced_accuracy_score(y, pred),
               mcc=M.matthews_corrcoef(y, pred), kappa=M.cohen_kappa_score(y, pred))
    if p.shape[1] == 2:
        tn, fp, fn, tp = M.confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                   precision=M.precision_score(y, pred, zero_division=0), f1=M.f1_score(y, pred, zero_division=0))
        out["auc"] = M.roc_auc_score(y, p[:, 1]) if len(np.unique(y)) == 2 else np.nan
    else:
        out.update(precision=M.precision_score(y, pred, average="macro", zero_division=0),
                   sensitivity=M.recall_score(y, pred, average="macro", zero_division=0),
                   f1=M.f1_score(y, pred, average="macro", zero_division=0))
        try:
            out["auc"] = M.roc_auc_score(y, p, multi_class="ovr", average="macro")
        except ValueError:
            out["auc"] = np.nan
    return {k: float(v) for k, v in out.items()}


def auc_score(y, p):
    from sklearn import metrics as M
    try:
        return M.roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else M.roc_auc_score(y, p, multi_class="ovr")
    except ValueError:
        return M.balanced_accuracy_score(y, p.argmax(1))


def tune_weights(y, p):
    """Class weights w (prediction = argmax(p * w)) maximising balanced accuracy on VALIDATION data.
    Binary: w = [t, 1 - t] is identical to the threshold rule p(positive) >= t."""
    from sklearn.metrics import balanced_accuracy_score as bas
    y = np.asarray(y); k = p.shape[1]
    if len(np.unique(y)) < k:
        return np.ones(k)
    if k == 2:
        s = np.unique(p[:, 1]); cands = np.r_[0.5, (s[:-1] + s[1:]) / 2] if len(s) > 1 else np.array([0.5])
        sc = np.array([bas(y, (p[:, 1] >= t).astype(int)) for t in cands])
        best = cands[np.isclose(sc, sc.max())]
        t = best[np.argmin(np.abs(best - 0.5))]           # among ties, the threshold closest to 0.5
        return np.array([t, 1 - t])
    grid = np.geomspace(0.25, 4, 17); best, bw = -1, np.ones(k)
    for a in grid:
        for b in grid:
            w = np.array([a, 1.0, b]); s_ = bas(y, (p * w).argmax(1))
            if s_ > best + 1e-9 or (abs(s_ - best) <= 1e-9 and np.abs(np.log(w)).sum() < np.abs(np.log(bw)).sum()):
                best, bw = s_, w
    return bw


def apply_weights(p, w):
    return (np.asarray(p) * w).argmax(1)


def subject_level(subjects, y, p):
    df = pd.DataFrame(p, columns=[f"p{i}" for i in range(p.shape[1])])
    df["subject"] = subjects; df["y"] = y
    g = df.groupby("subject").mean()
    return g.index.values, g["y"].values.astype(int), g[[c for c in g.columns if c.startswith("p")]].values


# ============================================================================ 5. TRAINING
def norm_stats(X):                     # per wrist x channel, training windows only
    return X.mean(axis=(0, 3), keepdims=True), X.std(axis=(0, 3), keepdims=True) + 1e-6


def train_torch(name, D, n_cls, n_tasks, seed, device, epochs):
    """D: dict with Xtr, ytr, ttr, Ftr, Xva, yva, tva, Fva, sva (val subject ids), Xte, tte, Fte."""
    import torch
    import torch.nn as nn
    set_seed(seed)
    nf = D["Ftr"].shape[1] if uses_feats(name) else 0
    model = build_model(name, n_cls, n_tasks, nf).to(device)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    Xtr, ytr, ttr, Ftr = T(D["Xtr"]), T(D["ytr"], torch.long), T(D["ttr"], torch.long), T(D["Ftr"])
    Xva, tva, Fva = T(D["Xva"]), T(D["tva"], torch.long), T(D["Fva"])
    cnt = np.bincount(D["ytr"], minlength=n_cls).astype(float)
    w = T(cnt.sum() / (n_cls * np.maximum(cnt, 1)))
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=HP["label_smoothing"])
    crit_val = nn.CrossEntropyLoss(weight=w.cpu())
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, wait, hist = -1e9, None, 0, []
    bs = HP["batch_size"]
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr), device=device); tl, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = Xtr[idx]
            xb = xb * (1 + HP["aug_scale"] * (2 * torch.rand(xb.shape[0], 2, 6, 1, device=device) - 1))
            xb = xb + HP["aug_jitter"] * torch.randn_like(xb)
            xb = torch.roll(xb, int(np.random.randint(-HP["aug_shift"], HP["aug_shift"] + 1)), dims=-1)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(xb, ttr[idx], Ftr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(idx); n += len(idx)
        sched.step()
        pv = predict_torch(model, Xva, tva, Fva, device)
        vl = float(crit_val(torch.log(torch.as_tensor(pv).clamp_min(1e-7)), torch.as_tensor(D["yva"])).item())
        _, ys_, ps_ = subject_level(D["sva"], D["yva"], pv)
        score = auc_score(ys_, ps_)
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(n, 1), val_loss=vl, val_subject_auc=score,
                         lr=opt.param_groups[0]["lr"]))
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    pva = predict_torch(model, Xva, tva, Fva, device)
    pte = predict_torch(model, T(D["Xte"]), T(D["tte"], torch.long), T(D["Fte"]), device)
    return model, hist, pva, pte, best


def predict_torch(model, X, t, F, device, bs=512):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                o = model(X[i:i + bs], t[i:i + bs], F[i:i + bs])
            out.append(torch.softmax(o.float(), 1).cpu().numpy())
    return np.concatenate(out)


def fit_tree(name, Ftr, ytr, Fva, Fte, seed, n_cls):
    from sklearn.utils.class_weight import compute_sample_weight
    if name == "rf_features":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(500, class_weight="balanced", n_jobs=-1, random_state=seed)
        m.fit(Ftr, ytr)
    else:
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                          tree_method="hist", n_jobs=-1, random_state=seed,
                          eval_metric="logloss" if n_cls == 2 else "mlogloss")
        m.fit(Ftr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    return m, m.predict_proba(Fva), m.predict_proba(Fte)


def run(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device = {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    X, meta, _ = load_cache(args.out, args.quick)
    fs = FS / HP["downsample"]
    Xd = downsample(X, HP["downsample"]).astype(np.float32)
    log("computing handcrafted features ...")
    Fraw = handcrafted(Xd, fs)
    Fnn = feat_transform(Fraw)
    tasks_all = sorted(meta.task.unique()); task_id = meta.task.map({t: i for i, t in enumerate(tasks_all)}).values
    Ftree = np.concatenate([Fraw, np.eye(len(tasks_all))[task_id]], 1)
    epochs = 2 if args.quick else int(os.environ.get("PADS_EPOCHS", HP["max_epochs"]))
    res_dir = os.path.join(args.out, f"quick_{RUNS}" if args.quick else RUNS)
    for cls_task in args.tasks:
        m, y_all = task_subset(meta, cls_task)
        idx_all = np.where(m)[0]; msub = meta.iloc[idx_all]; y = y_all[idx_all].astype(int)
        n_cls = len(CLS_TASKS[cls_task]["keep"])
        for seed in args.seeds:
            folds = subject_folds(msub, y, HP["n_folds"], seed)
            for model_name in args.models:
                if model_name == "xgb_features":
                    try:
                        import xgboost  # noqa: F401
                    except ImportError:
                        log("xgboost not installed - skipping xgb_features"); continue
                for k, (tr_s, va_s, te_s) in enumerate(folds):
                    out_json = os.path.join(res_dir, cls_task, model_name, f"seed{seed}_fold{k}.json")
                    if os.path.exists(out_json):
                        continue
                    os.makedirs(os.path.dirname(out_json), exist_ok=True)
                    sel = lambda S: np.where(msub.subject.isin(S).values)[0]
                    tr, va, te = sel(tr_s), sel(va_s), sel(te_s)
                    gi = lambda ii: idx_all[ii]
                    t0 = time.time(); val_auc = None
                    if model_name in TREE_MODELS:
                        _, pva, pte = fit_tree(model_name, Ftree[gi(tr)], y[tr], Ftree[gi(va)], Ftree[gi(te)], seed, n_cls)
                        hist, n_params = [], None
                    else:
                        mu, sd = norm_stats(Xd[gi(tr)])
                        cols = feat_cols(model_name)
                        fmu = Fnn[gi(tr)][:, cols].mean(0); fsd = Fnn[gi(tr)][:, cols].std(0) + 1e-6
                        Z = lambda ii: (Xd[gi(ii)] - mu) / sd
                        Fz = lambda ii: np.clip((Fnn[gi(ii)][:, cols] - fmu) / fsd, -10, 10).astype(np.float32)
                        D = dict(Xtr=Z(tr), ytr=y[tr], ttr=task_id[gi(tr)], Ftr=Fz(tr),
                                 Xva=Z(va), yva=y[va], tva=task_id[gi(va)], Fva=Fz(va), sva=msub.subject.values[va],
                                 Xte=Z(te), tte=task_id[gi(te)], Fte=Fz(te))
                        model, hist, pva, pte, val_auc = train_torch(model_name, D, n_cls, len(tasks_all),
                                                                     seed * 100 + k, device, epochs)
                        n_params = int(sum(p.numel() for p in model.parameters()))
                        if model_name == PROPOSED and seed == args.seeds[0] and not args.quick:
                            mdir = os.path.join(args.out, MODELS); os.makedirs(mdir, exist_ok=True)
                            torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, fmu=fmu, fsd=fsd, cols=cols,
                                            tasks=tasks_all, n_cls=n_cls),
                                       os.path.join(mdir, f"{cls_task}_{PROPOSED}_fold{k}.pt"))
                    # decision rule tuned on validation subjects / windows only
                    _, ysv, psv = subject_level(msub.subject.values[va], y[va], pva)
                    w_subj, w_win = tune_weights(ysv, psv), tune_weights(y[va], pva)
                    s_ids, ys, ps = subject_level(msub.subject.values[te], y[te], pte)
                    sp, wp = apply_weights(ps, w_subj), apply_weights(pte, w_win)
                    rec = dict(task=cls_task, model=model_name, seed=seed, fold=k, n_params=n_params,
                               train_seconds=time.time() - t0, epochs_run=len(hist), best_val_subject_auc=val_auc,
                               n_train_subjects=len(tr_s), n_val_subjects=len(va_s), n_test_subjects=len(te_s),
                               w_subject=w_subj.tolist(), w_window=w_win.tolist(),
                               subject=compute_metrics(ys, ps, sp), subject_argmax=compute_metrics(ys, ps),
                               window=compute_metrics(y[te], pte, wp), window_argmax=compute_metrics(y[te], pte),
                               history=hist)
                    np.savez(out_json.replace(".json", "_preds.npz"), win_subject=msub.subject.values[te],
                             win_task=msub.task.values[te], win_y=y[te], win_p=pte, win_pred=wp,
                             subj=s_ids, subj_y=ys, subj_p=ps, subj_pred=sp)
                    with open(out_json, "w") as f:
                        json.dump(rec, f, indent=1)
                    log(f"{cls_task:12s} {model_name:16s} seed{seed} fold{k}  subject bal.acc="
                        f"{rec['subject']['balanced_accuracy']:.3f} AUC={rec['subject']['auc']:.3f} "
                        f"({rec['train_seconds']:.0f}s, {len(hist)} ep)")
    log("run stage finished")


# ============================================================================ 6. ANALYSIS
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 110})
    return plt


def savefig(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(figdir, name + ".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


COLORS = {"HC": "#2a9d8f", "PD": "#e76f51", "DD": "#6d6875"}


def load_runs(res_dir):
    recs = []
    for p in glob.glob(os.path.join(res_dir, "*", "*", "seed*_fold*.json")):
        with open(p) as f:
            r = json.load(f)
        for lvl in ["window", "subject", "subject_argmax", "window_argmax"]:
            for k, v in r.get(lvl, {}).items():
                r[f"{lvl}_{k}"] = v
        recs.append(r)
    return pd.DataFrame(recs)


def pooled_preds(res_dir, task, model, seed):
    fs = sorted(glob.glob(os.path.join(res_dir, task, model, f"seed{seed}_fold*_preds.npz")))
    if not fs:
        return None
    d = [np.load(f, allow_pickle=True) for f in fs]
    return {k: np.concatenate([x[k] for x in d]) for k in d[0].files}


def mean_sd(s):
    s = pd.Series(s).dropna()
    if not len(s):
        return ""
    return f"{100 * s.mean():.2f} ± {100 * s.std(ddof=1 if len(s) > 1 else 0):.2f}"


def delong(y, p1, p2):
    """Two-sided DeLong test for correlated ROC AUCs."""
    from scipy import stats
    y = np.asarray(y); pos, neg = p1[y == 1], p1[y == 0]
    def v(pp):
        P, N = pp[y == 1], pp[y == 0]
        psi = (P[:, None] > N[None, :]) + 0.5 * (P[:, None] == N[None, :])
        return psi.mean(1), psi.mean(0), psi.mean()
    v10a, v01a, a1 = v(p1); v10b, v01b, a2 = v(p2)
    s10 = np.cov(np.vstack([v10a, v10b])); s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / len(pos) + s01 / len(neg)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return a1, a2, 2 * stats.norm.sf(abs(z))


def analyze(args):
    plt = _plt()
    from scipy import signal, stats
    from sklearn import metrics as M
    out = args.out
    res_dir = os.path.join(out, RUNS)
    tdir, fdir = os.path.join(out, TABLES), os.path.join(out, FIGURES)
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    X, meta, subj = load_cache(out)
    seed0 = args.seeds[0]

    # ---------------- 6.1 dataset tables and figures
    log("dataset tables ...")
    s = subj.loc[subj.index.isin(meta.subject.unique())].copy()
    s["group"] = s.label.map(LABELS)
    rows = []
    for g in ["HC", "PD", "DD", "All"]:
        d = s if g == "All" else s[s.group == g]
        r = {"Group": g, "Subjects": len(d)}
        if "age" in d:
            r["Age (mean ± SD)"] = f"{d.age.mean():.1f} ± {d.age.std():.1f}"
        if "gender" in d:
            r["Female / Male"] = f"{(d.gender == 'female').sum()} / {(d.gender == 'male').sum()}"
        if "handedness" in d:
            r["Right / Left handed"] = f"{(d.handedness == 'right').sum()} / {(d.handedness == 'left').sum()}"
        if "age_at_diagnosis" in d and g in ("PD", "DD"):
            dur = (d.age - pd.to_numeric(d.age_at_diagnosis, errors="coerce"))
            r["Disease duration, years (mean ± SD)"] = f"{dur.mean():.1f} ± {dur.std():.1f}"
        r["Windows"] = int(meta.subject.isin(d.index).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(tdir, "table1_dataset_demographics.csv"), index=False)
    if "condition" in s:
        s.condition.value_counts().rename("Subjects").to_csv(os.path.join(tdir, "table1b_conditions.csv"))
    wt = meta.assign(group=meta.label.map(LABELS)).pivot_table(index="task", columns="group", values="subject",
                                                               aggfunc="count", fill_value=0)
    wt["Total"] = wt.sum(1); wt.to_csv(os.path.join(tdir, "table2_windows_per_task.csv"))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    c = s.group.value_counts().reindex(["HC", "PD", "DD"])
    ax[0].bar(c.index, c.values, color=[COLORS[k] for k in c.index]); ax[0].set_ylabel("Subjects")
    ax[0].set_title("(a) Subjects per diagnostic group")
    for i, v in enumerate(c.values): ax[0].text(i, v, str(v), ha="center", va="bottom")
    if "age" in s:
        for g in ["HC", "PD", "DD"]:
            ax[1].hist(s[s.group == g].age.dropna(), bins=15, alpha=0.6, color=COLORS[g], label=g)
        ax[1].set_xlabel("Age (years)"); ax[1].set_ylabel("Subjects"); ax[1].legend(); ax[1].set_title("(b) Age distribution")
    savefig(fig, fdir, "fig2_dataset_distribution")

    # ---------------- 6.2 signal examples, spectra and bilateral asymmetry
    log("signal figures and asymmetry analysis ...")
    g3 = X[:, :, 3:6]
    f, P = signal.welch(g3 - g3.mean(-1, keepdims=True), fs=FS, nperseg=256, axis=-1)
    P = P.sum(2)                                                         # (N, 2 wrists, F)
    task_ex = "Relaxed1" if "Relaxed1" in set(meta.segment) else meta.segment.iloc[0]
    fig, ax = plt.subplots(2, 2, figsize=(10, 5), sharex=True)
    t = np.arange(T_RAW) / FS
    for j, g in enumerate([0, 1]):
        i = np.where((meta.label == g).values & (meta.segment == task_ex).values)[0]
        if len(i) == 0:
            continue
        i = i[0]
        for w in range(2):
            for c_ in range(3, 6):
                ax[j, w].plot(t, X[i, w, c_], lw=0.6, label=CH[c_])
            ax[j, w].set_title(f"{LABELS[g]} - {WRISTS[w]} wrist ({task_ex})")
            ax[j, w].set_ylabel("rad/s")
    ax[1, 0].set_xlabel("Time (s)"); ax[1, 1].set_xlabel("Time (s)"); ax[0, 0].legend(fontsize=7, ncol=3)
    savefig(fig, fdir, "fig3_example_bilateral_signals")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for w in range(2):
        for g in [0, 1, 2]:
            m_ = (meta.label == g).values
            ax[w].plot(f, np.log10(P[m_, w].mean(0) + 1e-12), color=COLORS[LABELS[g]], label=LABELS[g])
        ax[w].axvspan(3, 7, color="grey", alpha=0.15); ax[w].set_xlim(0, 20)
        ax[w].set_title(f"{WRISTS[w]} wrist"); ax[w].set_xlabel("Frequency (Hz)")
    ax[0].set_ylabel("log10 PSD (gyroscope, sum of axes)"); ax[0].legend()
    savefig(fig, fdir, "fig4_tremor_band_spectra")

    band = (f >= 3) & (f <= 7)
    bp = P[..., band].sum(-1)
    ai = np.abs(bp[:, 0] - bp[:, 1]) / (bp[:, 0] + bp[:, 1] + 1e-12)
    sa = meta.assign(ai=ai).groupby("subject").agg(ai=("ai", "mean"), label=("label", "first"))
    sa["group"] = sa.label.map(LABELS)
    rows = []
    for g in ["HC", "PD", "DD"]:
        v = sa[sa.group == g].ai
        rows.append({"Group": g, "n": len(v), "Asymmetry index median [IQR]":
                     f"{v.median():.3f} [{v.quantile(.25):.3f}-{v.quantile(.75):.3f}]"})
    tests = []
    for a, b in [("PD", "HC"), ("PD", "DD"), ("DD", "HC")]:
        u, p_ = stats.mannwhitneyu(sa[sa.group == a].ai, sa[sa.group == b].ai)
        r_rb = 1 - 2 * u / (len(sa[sa.group == a]) * len(sa[sa.group == b]))
        tests.append({"Comparison": f"{a} vs {b}", "Mann-Whitney U": u, "p-value": p_,
                      "Rank-biserial r": round(-r_rb, 3)})
    kw = stats.kruskal(*[sa[sa.group == g].ai for g in ["HC", "PD", "DD"]])
    tests.append({"Comparison": "Kruskal-Wallis (3 groups)", "Mann-Whitney U": kw.statistic, "p-value": kw.pvalue})
    pd.DataFrame(rows).to_csv(os.path.join(tdir, "table3_asymmetry_index.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(tdir, "table3b_asymmetry_tests.csv"), index=False)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    bx = ax.boxplot([sa[sa.group == g].ai.values for g in ["HC", "PD", "DD"]], patch_artist=True, showfliers=False)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["HC", "PD", "DD"])
    for patch, g in zip(bx["boxes"], ["HC", "PD", "DD"]): patch.set_facecolor(COLORS[g]); patch.set_alpha(0.6)
    ax.set_ylabel("Tremor-band (3-7 Hz) asymmetry index"); ax.set_title("Bilateral asymmetry by group")
    savefig(fig, fdir, "fig5_asymmetry_index")

    # ---------------- 6.3 results tables
    if not os.path.isdir(res_dir):
        log(f"no {RUNS}/ folder yet - stopping after dataset analysis"); return
    R = load_runs(res_dir)
    R.drop(columns=["history"]).to_csv(os.path.join(tdir, "all_fold_results.csv"), index=False)
    mets = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "mcc", "kappa"]
    def summary(df, level):
        rows = []
        for (tk, mo), g in df.groupby(["task", "model"]):
            r = {"Task": TASK_LABEL[tk], "Model": MODEL_LABEL.get(mo, mo), "Seeds": g.seed.nunique(), "Folds": len(g)}
            for m_ in mets:
                if f"{level}_{m_}" in g:
                    r[m_] = mean_sd(g[f"{level}_{m_}"])
            rows.append(r)
        return pd.DataFrame(rows)
    order = [PROPOSED] + BASELINES
    main = R[R.model.isin(order)]
    summary(main, "subject").to_csv(os.path.join(tdir, "table4_main_results_subject_level.csv"), index=False)
    summary(main, "subject_argmax").to_csv(os.path.join(tdir, "table4b_main_results_subject_level_argmax.csv"), index=False)
    summary(main, "window").to_csv(os.path.join(tdir, "table5_main_results_window_level.csv"), index=False)
    abl = R[R.model.isin([PROPOSED] + ABLATIONS) & (R.seed == seed0)]
    summary(abl, "subject").to_csv(os.path.join(tdir, "table6_ablation_subject_level.csv"), index=False)

    rng = np.random.RandomState(0); rows = []
    for tk in CLS_TASKS:
        for mo in order + ABLATIONS:
            pp = pooled_preds(res_dir, tk, mo, seed0)
            if pp is None:
                continue
            y, p, pr = pp["subj_y"], pp["subj_p"], pp["subj_pred"]; base = compute_metrics(y, p, pr); boots = []
            for _ in range(HP["bootstrap"]):
                i = rng.randint(0, len(y), len(y))
                if len(np.unique(y[i])) < p.shape[1]:
                    continue
                boots.append(compute_metrics(y[i], p[i], pr[i]))
            B = pd.DataFrame(boots); r = {"Task": TASK_LABEL[tk], "Model": MODEL_LABEL.get(mo, mo), "Subjects": len(y)}
            for m_ in [k for k in ["balanced_accuracy", "auc", "f1", "sensitivity", "specificity"] if k in base]:
                r[m_] = f"{100 * base[m_]:.2f} [{100 * B[m_].quantile(.025):.2f}-{100 * B[m_].quantile(.975):.2f}]"
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(tdir, "table7_pooled_subject_results_95CI.csv"), index=False)

    rows = []
    for tk in CLS_TASKS:
        ref = pooled_preds(res_dir, tk, PROPOSED, seed0)
        if ref is None:
            continue
        for mo in BASELINES + ABLATIONS:
            o = pooled_preds(res_dir, tk, mo, seed0)
            if o is None:
                continue
            j = pd.Series(range(len(o["subj"])), index=o["subj"]).loc[ref["subj"]].values
            y = ref["subj_y"]; pa, pb = ref["subj_p"], o["subj_p"][j]
            r = {"Task": TASK_LABEL[tk], "Compared with": MODEL_LABEL.get(mo, mo)}
            ca, cb = ref["subj_pred"] == y, o["subj_pred"][j] == y
            b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            r["McNemar p"] = stats.binomtest(b01, b01 + b10).pvalue if b01 + b10 > 0 else 1.0
            if pa.shape[1] == 2:
                a1, a2, pdl = delong(y, pa[:, 1], pb[:, 1])
                r.update({"AUC proposed": round(a1, 4), "AUC other": round(a2, 4), "DeLong p": pdl})
            fa = R[(R.task == tk) & (R.model == PROPOSED) & (R.seed == seed0)].sort_values("fold").subject_balanced_accuracy.values
            fb = R[(R.task == tk) & (R.model == mo) & (R.seed == seed0)].sort_values("fold").subject_balanced_accuracy.values
            if len(fa) == len(fb) and len(fa) > 1:
                r["Wilcoxon p (fold bal.acc)"] = stats.wilcoxon(fa, fb).pvalue if np.any(fa != fb) else 1.0
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(tdir, "table8_statistical_tests.csv"), index=False)

    rows = []
    for tk in ["hc_pd", "pd_dd"]:
        pp = pooled_preds(res_dir, tk, PROPOSED, seed0)
        if pp is None:
            continue
        for task_name in sorted(set(pp["win_task"])):
            m_ = pp["win_task"] == task_name
            if len(np.unique(pp["win_y"][m_])) == 2:
                rows.append({"Classification": TASK_LABEL[tk], "Motor task": task_name,
                             "AUC": M.roc_auc_score(pp["win_y"][m_], pp["win_p"][m_, 1]),
                             "Balanced accuracy": M.balanced_accuracy_score(pp["win_y"][m_], pp["win_pred"][m_])})
    TA = pd.DataFrame(rows); TA.to_csv(os.path.join(tdir, "table9_per_motor_task.csv"), index=False)
    if len(TA):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        piv = TA.pivot(index="Motor task", columns="Classification", values="AUC")
        piv.sort_values(piv.columns[0]).plot.barh(ax=ax, color=["#e76f51", "#6d6875"][:piv.shape[1]])
        ax.set_xlabel("Window-level AUC (HBA-TCN)"); ax.set_xlim(0.4, 1.0); ax.legend(fontsize=8)
        savefig(fig, fdir, "fig11_per_motor_task_auc")

    # pilot (v1) vs final (v2), proposed and BA-TCN, for transparency
    v1 = os.path.join(out, "runs")
    if os.path.isdir(v1):
        R1 = load_runs(v1); rows = []
        for tk in CLS_TASKS:
            for lab, df_, lvl in [("Pilot: BA-TCN, argmax, loss-based early stopping",
                                   R1[(R1.task == tk) & (R1.model == "batcn")], "subject"),
                                  ("Final: BA-TCN (no handcrafted branch), tuned decision",
                                   R[(R.task == tk) & (R.model == "abl_no_feats")], "subject"),
                                  ("Final: HBA-TCN, argmax", R[(R.task == tk) & (R.model == PROPOSED)], "subject_argmax"),
                                  ("Final: HBA-TCN, tuned decision", R[(R.task == tk) & (R.model == PROPOSED)], "subject")]:
                if len(df_):
                    rows.append({"Task": TASK_LABEL[tk], "Configuration": lab, "Folds": len(df_),
                                 "Balanced accuracy": mean_sd(df_[f"{lvl}_balanced_accuracy"]),
                                 "AUC": mean_sd(df_[f"{lvl}_auc"])})
        pd.DataFrame(rows).to_csv(os.path.join(tdir, "table14_pilot_vs_final.csv"), index=False)

    # ---------------- 6.4 result figures
    log("result figures ...")
    hfile = os.path.join(res_dir, "hc_pd", PROPOSED, f"seed{seed0}_fold0.json")
    if os.path.exists(hfile):
        with open(hfile) as fh:
            h = pd.DataFrame(json.load(fh)["history"])
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(h.epoch, h.train_loss, label="Training"); ax[0].plot(h.epoch, h.val_loss, label="Validation")
        ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss"); ax[0].legend(); ax[0].set_title("(a) Loss")
        ax[1].plot(h.epoch, h.val_subject_auc, color="#e76f51"); ax[1].set_xlabel("Epoch")
        ax[1].set_ylabel("Validation subject-level AUC"); ax[1].set_title("(b) Validation performance")
        savefig(fig, fdir, "fig6_training_curves_hc_pd_fold1")

    tks = [t for t in CLS_TASKS if pooled_preds(res_dir, t, PROPOSED, seed0) is not None]
    if tks:
        fig, ax = plt.subplots(1, len(tks), figsize=(3.6 * len(tks), 3.2))
        ax = np.atleast_1d(ax)
        for a, tk in zip(ax, tks):
            pp = pooled_preds(res_dir, tk, PROPOSED, seed0); names = CLS_TASKS[tk]["names"]
            cm = M.confusion_matrix(pp["subj_y"], pp["subj_pred"], labels=range(len(names)))
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    a.text(j, i, f"{cm[i, j]}\n({100 * cmn[i, j]:.1f}%)", ha="center", va="center",
                           color="white" if cmn[i, j] > .5 else "black", fontsize=8)
            a.set_xticks(range(len(names))); a.set_xticklabels(names); a.set_yticks(range(len(names)))
            a.set_yticklabels(names); a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(TASK_LABEL[tk])
        savefig(fig, fdir, "fig7_confusion_matrices_subject_level")

        bt = [t for t in tks if t != "three_class"]
        if bt:
            fig, ax = plt.subplots(1, len(bt), figsize=(4 * len(bt), 3.6))
            ax = np.atleast_1d(ax)
            for a, tk in zip(ax, bt):
                for mo, col, lw in [(PROPOSED, "k", 2), ("xgb_features", "#2a9d8f", 1.2), ("rf_features", "#e9c46a", 1.2),
                                    ("abl_no_feats", "#8d99ae", 1.2), ("cnn_transformer", "#6d6875", 1.2)]:
                    pp = pooled_preds(res_dir, tk, mo, seed0)
                    if pp is None:
                        continue
                    fpr, tpr, _ = M.roc_curve(pp["subj_y"], pp["subj_p"][:, 1])
                    a.plot(fpr, tpr, color=col, lw=lw, label=f"{MODEL_LABEL[mo]} (AUC {M.auc(fpr, tpr):.3f})")
                a.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
                a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
                a.set_title(TASK_LABEL[tk]); a.legend(fontsize=6.5, loc="lower right")
            savefig(fig, fdir, "fig8_roc_curves_subject_level")

    def bars(models, fname, title):
        tks_ = [t for t in CLS_TASKS if ((R.task == t) & R.model.isin(models)).any()]
        if not tks_:
            return
        fig, ax = plt.subplots(1, len(tks_), figsize=(4.6 * len(tks_), 4.0), sharey=True)
        ax = np.atleast_1d(ax)
        for a, tk in zip(ax, tks_):
            g = R[(R.task == tk) & R.model.isin(models) & (R.seed == seed0)].groupby("model")
            mu = g.subject_balanced_accuracy.mean().reindex(models).dropna()
            sd = g.subject_balanced_accuracy.std().reindex(mu.index)
            col = ["#e76f51" if m_ == PROPOSED else "#8d99ae" for m_ in mu.index]
            a.barh([MODEL_LABEL.get(m_, m_) for m_ in mu.index], 100 * mu.values, xerr=100 * sd.values, color=col)
            a.set_xlabel("Subject-level balanced accuracy (%)"); a.set_title(TASK_LABEL[tk])
            a.set_xlim(max(0, 100 * mu.min() - 15), 100); a.invert_yaxis()
        fig.suptitle(title)
        savefig(fig, fdir, fname)
    bars(order, "fig9_baseline_comparison", "Comparison with baseline models (5-fold, subject-wise)")
    bars([PROPOSED] + ABLATIONS, "fig10_ablation_study", "Ablation study")

    try:
        xai_and_efficiency(out, X, meta, tdir, fdir, plt)
    except Exception as e:
        import traceback; traceback.print_exc()
        log(f"XAI/efficiency step failed: {e}")

    pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in HP.items()]).to_csv(
        os.path.join(tdir, "table12_hyperparameters.csv"), index=False)
    log(f"analysis finished - tables in {tdir}, figures in {fdir}")


def xai_and_efficiency(out, X, meta, tdir, fdir, plt):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mfiles = sorted(glob.glob(os.path.join(out, MODELS, f"hc_pd_{PROPOSED}_fold*.pt")))
    Xd = downsample(X, HP["downsample"]).astype(np.float32)
    fs = FS / HP["downsample"]
    if mfiles:
        log("Integrated Gradients ...")
        Fnn = feat_transform(handcrafted(Xd, fs))
        fnames = np.array(feature_names())
        res_dir = os.path.join(out, RUNS)
        attr_ch, attr_t, attr_task, attr_f, comp_err, share = [], [], [], [], [], []
        for mf in mfiles:
            k = int(re.search(r"fold(\d+)", mf).group(1))
            ck = torch.load(mf, map_location=device, weights_only=False)
            cols = ck["cols"]
            model = build_model(PROPOSED, ck["n_cls"], len(ck["tasks"]), len(cols)).to(device)
            model.load_state_dict(ck["state"]); model.eval()
            d = np.load(os.path.join(res_dir, "hc_pd", PROPOSED, f"seed0_fold{k}_preds.npz"), allow_pickle=True)
            idx = np.where(meta.subject.isin(set(d["subj"])).values & meta.label.isin([0, 1]).values)[0]
            rng = np.random.RandomState(k); idx = rng.choice(idx, min(300, len(idx)), replace=False)
            x = torch.as_tensor((Xd[idx] - ck["mu"]) / ck["sd"], dtype=torch.float32, device=device)
            fz = torch.as_tensor(np.clip((Fnn[idx][:, cols] - ck["fmu"]) / ck["fsd"], -10, 10), dtype=torch.float32,
                                 device=device)
            tmap = {t: i for i, t in enumerate(ck["tasks"])}
            tt = torch.as_tensor([tmap[t] for t in meta.task.values[idx]], device=device)
            y = torch.as_tensor(meta.label.values[idx], device=device)
            for i in range(0, len(idx), 32):
                xb, fb, tb, yb = x[i:i + 32], fz[i:i + 32], tt[i:i + 32], y[i:i + 32]
                tx, tf = torch.zeros_like(xb), torch.zeros_like(fb)
                for a in (torch.arange(HP["ig_steps"], device=device) + 0.5) / HP["ig_steps"]:
                    xi = (a * xb).requires_grad_(True); fi = (a * fb).requires_grad_(True)
                    o = model(xi, tb, fi).gather(1, yb[:, None]).sum()
                    gx, gf = torch.autograd.grad(o, [xi, fi])
                    tx += gx; tf += gf
                igx, igf = xb * tx / HP["ig_steps"], fb * tf / HP["ig_steps"]     # baseline = 0 (training mean)
                with torch.no_grad():
                    f1 = model(xb, tb, fb).gather(1, yb[:, None]).squeeze(1)
                    f0 = model(torch.zeros_like(xb), tb, torch.zeros_like(fb)).gather(1, yb[:, None]).squeeze(1)
                tot = igx.sum((1, 2, 3)) + igf.sum(1)
                comp_err.append(((tot - (f1 - f0)).abs() / (f1 - f0).abs().clamp_min(1e-6)).cpu().numpy())
                A = igx.abs().detach().cpu().numpy(); Af = igf.abs().detach().cpu().numpy()
                share.append(A.sum((1, 2, 3)) / (A.sum((1, 2, 3)) + Af.sum(1) + 1e-12))
                attr_ch.append(np.c_[A.sum(-1).reshape(len(A), 12), yb.cpu().numpy()])
                attr_t.append(A.sum((1, 2)) / (A.sum((1, 2, 3))[:, None] + 1e-12))
                attr_task.append(pd.DataFrame({"task": meta.task.values[idx][i:i + 32], "total": A.sum((1, 2, 3)),
                                               "left": A[:, 0].sum((1, 2)), "right": A[:, 1].sum((1, 2))}))
                fr = np.zeros((len(Af), len(fnames))); fr[:, cols] = Af / (Af.sum(1, keepdims=True) + 1e-12)
                attr_f.append(fr)
        C = np.concatenate(attr_ch); lab = C[:, -1]; C = C[:, :12]
        Cn = C / C.sum(1, keepdims=True)
        pd.DataFrame({"Channel": [f"{w}_{c}" for w in WRISTS for c in CH], "All windows": Cn.mean(0),
                      "HC windows": Cn[lab == 0].mean(0), "PD windows": Cn[lab == 1].mean(0)}).to_csv(
            os.path.join(tdir, "table10_ig_channel_importance.csv"), index=False)
        Fi = np.concatenate(attr_f).mean(0)
        top = np.argsort(-Fi)[:20]
        pd.DataFrame({"Rank": range(1, 21), "Handcrafted feature": fnames[top], "Share of feature-branch |IG|": Fi[top]}
                     ).to_csv(os.path.join(tdir, "table10b_ig_top_handcrafted_features.csv"), index=False)
        TT = pd.concat(attr_task)
        tt_ = TT.groupby("task").agg(mean_attr=("total", "mean"), left_share=("left", "sum"), right_share=("right", "sum"))
        s_ = tt_.left_share + tt_.right_share; tt_["left_share"] /= s_; tt_["right_share"] /= s_
        tt_.to_csv(os.path.join(tdir, "table11_ig_task_and_wrist_share.csv"))
        ce = np.concatenate(comp_err); sh = np.concatenate(share)
        with open(os.path.join(tdir, "ig_completeness_check.txt"), "w") as fh:
            fh.write(f"Integrated Gradients completeness: median relative error = {np.median(ce):.4f}, "
                     f"mean = {ce.mean():.4f} over {len(ce)} windows, {HP['ig_steps']} midpoint steps\n"
                     f"Share of total |IG| on the raw-signal (deep) branch: median {np.median(sh):.3f} "
                     f"[IQR {np.percentile(sh, 25):.3f}-{np.percentile(sh, 75):.3f}]; "
                     f"remainder on the handcrafted-feature branch\n")

        fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.2, 1, 1.1]})
        H = np.vstack([Cn[lab == 0].mean(0).reshape(2, 6), Cn[lab == 1].mean(0).reshape(2, 6)])
        im = ax[0].imshow(H, cmap="magma", aspect="auto")
        ax[0].set_xticks(range(6)); ax[0].set_xticklabels(CH, rotation=30)
        ax[0].set_yticks(range(4)); ax[0].set_yticklabels(["HC - Left", "HC - Right", "PD - Left", "PD - Right"])
        for i in range(4):
            for j in range(6):
                ax[0].text(j, i, f"{100 * H[i, j]:.1f}", ha="center", va="center", fontsize=7,
                           color="white" if H[i, j] < H.max() * 0.6 else "black")
        fig.colorbar(im, ax=ax[0], fraction=0.04); ax[0].set_title("(a) Raw-signal |IG| by wrist and channel")
        Tm = np.concatenate(attr_t)
        kw = max(1, int(0.5 * FS / HP["downsample"]))
        Tm = np.apply_along_axis(lambda r: np.convolve(r, np.ones(kw) / kw, mode="same"), 1, Tm)
        tt_s = np.arange(Tm.shape[1]) * HP["downsample"] / FS
        ax[1].plot(tt_s, Tm.mean(0), color="#e76f51", lw=1)
        ax[1].fill_between(tt_s, np.percentile(Tm, 25, 0), np.percentile(Tm, 75, 0), alpha=0.25, color="#e76f51")
        ax[1].set_xlabel("Time within window (s)"); ax[1].set_ylabel("Share of attribution")
        ax[1].set_title("(b) Temporal attribution profile")
        t10 = top[:10][::-1]
        ax[2].barh(fnames[t10], Fi[t10], color="#2a9d8f"); ax[2].tick_params(axis="y", labelsize=7)
        ax[2].set_xlabel("Share of feature-branch |IG|"); ax[2].set_title("(c) Top handcrafted features")
        savefig(fig, fdir, "fig12_integrated_gradients")

        fig, ax = plt.subplots(figsize=(7, 3.4))
        tt_.sort_values("mean_attr")[["left_share", "right_share"]].plot.barh(stacked=True, ax=ax, color=["#264653", "#e9c46a"])
        ax.set_xlabel("Share of raw-signal attribution"); ax.legend(["Left wrist", "Right wrist"], fontsize=8)
        ax.set_title("IG attribution share per motor task (PD vs HC)")
        savefig(fig, fdir, "fig13_ig_wrist_share_per_task")
    else:
        log("no saved HBA-TCN models - skipping XAI")

    log("efficiency ...")
    t0 = time.perf_counter(); handcrafted(Xd[:200], fs); fx_ms = (time.perf_counter() - t0) / 200 * 1000
    rows = []
    x1 = torch.zeros(1, 2, 6, Xd.shape[-1]); t1 = torch.zeros(1, dtype=torch.long)
    n_tasks = len(meta.task.unique())
    for mo in [PROPOSED, "abl_no_feats"] + [b for b in BASELINES if b not in TREE_MODELS]:
        nf = len(feat_cols(mo)) if uses_feats(mo) else 0
        f1_ = torch.zeros(1, max(nf, 1))
        m_ = build_model(mo, 2, n_tasks, nf).eval()
        n = sum(p.numel() for p in m_.parameters())
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as fc:
                m_(x1, t1, f1_)
            fl = fc.get_total_flops() / 1e6
        except Exception:
            fl = np.nan
        with torch.no_grad():
            for _ in range(10): m_(x1, t1, f1_)
            t0 = time.perf_counter()
            for _ in range(100): m_(x1, t1, f1_)
            cpu = (time.perf_counter() - t0) * 10
        g = np.nan
        if torch.cuda.is_available():
            mg = m_.cuda(); xg, tg, fg = x1.cuda(), t1.cuda(), f1_.cuda()
            with torch.no_grad():
                for _ in range(20): mg(xg, tg, fg)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(200): mg(xg, tg, fg)
                torch.cuda.synchronize(); g = (time.perf_counter() - t0) * 5
        rows.append({"Model": MODEL_LABEL[mo], "Parameters": n, "Size (MB, fp32)": round(n * 4 / 2 ** 20, 3),
                     "FLOPs per window (M)": round(fl, 1) if fl == fl and fl > 0 else "n/a (LSTM not counted)",
                     "CPU latency (ms/window)": round(cpu, 2),
                     "GPU latency (ms/window)": round(g, 3) if g == g else "n/a",
                     "Feature extraction (ms/window, CPU)": round(fx_ms, 2) if uses_feats(mo) else "-"})
    pd.DataFrame(rows).to_csv(os.path.join(tdir, "table13_efficiency.csv"), index=False)




# ############################################################################################################
# ===================================== VERSION 3: REVISION EXPERIMENTS ======================================
# ############################################################################################################
# Everything above this line is the unchanged v2 code (it still reads the v2 cache and v2 results).
# Everything below writes only to new folders: runs_v3, tables_v3, figures_v3, models_v3.
#
# Stages added for the reviewer revision:
#   valpreds  -> validation-subject predictions of the saved v2 HBA-TCN models (seed 0), used for recalibration;
#                also checks that the saved models reproduce the v2 test predictions.
#   diag      -> preprocessing diagnostics without training: mean-downsampling vs anti-aliased decimation of the
#                handcrafted features, 1-Hz band-power grid per subject/task/wrist (for asymmetry sensitivity
#                analyses), vibration-cue check on raw recordings.
#   run3      -> new training runs: ablations for more seeds, feature-augmented deep baselines, preprocessing and
#                augmentation variants of HBA-TCN, HBA-TCN replicates with saved models; validation predictions are
#                saved for every fold.
#   xai3      -> Integrated Gradients across seeds and reference baselines on all test windows, deletion/insertion
#                faithfulness curves, group permutation importance, attribution stability.
#   eff3      -> inference time and size of the random forest and XGBoost models.
#   summary3  -> mean ± SD tables of every v3 run.

RUNS3, TABLES3, FIGURES3, MODELS3 = "runs_v3", "tables_v3", "figures_v3", "models_v3"

FEAT_BASELINES = ["cnn1d_f", "bilstm_f", "transformer_f", "cnn_transformer_f", "deepconvlstm_f"]
VARIANTS = {                        # HBA-TCN trained with a different pipeline (architecture unchanged)
    "hbatcn_aa": dict(prep="decimate", bands=None, aug="independent"),
    "hbatcn_bandsB": dict(prep="mean", bands=[(0.5, 4), (4, 8), (8, 12)], aug="independent"),
    "hbatcn_symaug": dict(prep="mean", bands=None, aug="shared"),
    "hbatcn_rep": dict(prep="mean", bands=None, aug="independent"),     # replicate with saved models (XAI)
}
MODEL_LABEL.update({
    "cnn1d_f": "1D-CNN + handcrafted + task", "bilstm_f": "BiLSTM + handcrafted + task",
    "transformer_f": "Transformer + handcrafted + task", "cnn_transformer_f": "CNN-Transformer + handcrafted + task",
    "deepconvlstm_f": "DeepConvLSTM + handcrafted + task",
    "hbatcn_aa": "HBA-TCN, anti-aliased decimation", "hbatcn_bandsB": "HBA-TCN, bands 0.5-4/4-8/8-12 Hz",
    "hbatcn_symaug": "HBA-TCN, same amplitude scale for both wrists", "hbatcn_rep": "HBA-TCN replicate",
})


def model_setup(name):
    v = VARIANTS.get(name, {})
    return v.get("prep", "mean"), v.get("bands") or BANDS, v.get("aug", "independent")


def arch_of(name):
    if name in FEAT_BASELINES:
        return name[:-2]
    if name in VARIANTS:
        return PROPOSED
    return name


def uses_feats3(name):
    return name in FEAT_BASELINES or name in VARIANTS or uses_feats(name)


def downsample_aa(X, f):
    """Anti-aliased decimation: zero-phase FIR low-pass (Hamming, order 20*f) before keeping every f-th sample."""
    from scipy import signal
    if f <= 1:
        return X
    return signal.decimate(X, f, ftype="fir", zero_phase=True, axis=-1).astype(np.float32)


def handcrafted_bands(X, fs, bands):
    global BANDS
    old = BANDS
    BANDS = [tuple(b) for b in bands]
    try:
        return handcrafted(X, fs)
    finally:
        BANDS = old


_PREP_CACHE = {}


def prep_data(X, prep, bands):
    key = (prep, tuple(tuple(b) for b in bands))
    if key not in _PREP_CACHE:
        log(f"preprocessing: downsampling={prep}, bands={bands}")
        Xd = (downsample_aa(X, HP["downsample"]) if prep == "decimate" else downsample(X, HP["downsample"])).astype(np.float32)
        Fraw = handcrafted_bands(Xd, FS / HP["downsample"], bands)
        _PREP_CACHE[key] = (Xd, Fraw, feat_transform(Fraw))
    return _PREP_CACHE[key]


def build_model3(name, n_cls, n_tasks, nf=0):
    import torch
    import torch.nn as nn
    if name in VARIANTS:
        return build_model(PROPOSED, n_cls, n_tasks, nf)
    if name not in FEAT_BASELINES:
        return build_model(name, n_cls, n_tasks, nf)

    class FeatAugmented(nn.Module):
        """Deep baseline encoder (its classifier removed) + the same handcrafted-feature MLP, task embedding and
        classifier head as HBA-TCN, so the only difference from HBA-TCN is the raw-signal encoder."""

        def __init__(self):
            super().__init__()
            base = build_model(arch_of(name), n_cls, n_tasks, 0)
            d = [m for m in base.h.modules() if isinstance(m, nn.Linear)][-1].in_features
            base.h = nn.Identity()
            self.base = base
            self.fb = nn.Sequential(nn.Dropout(0.1), nn.Linear(nf, HP["feat_hidden"]), nn.GELU(), nn.Dropout(0.3))
            self.temb = nn.Embedding(n_tasks, HP["task_emb"])
            self.head = nn.Sequential(nn.Linear(d + HP["feat_hidden"] + HP["task_emb"], 64), nn.GELU(),
                                      nn.Dropout(0.3), nn.Linear(64, n_cls))

        def forward(self, x, task, f=None):
            return self.head(torch.cat([self.base(x, task), self.fb(f), self.temb(task)], 1))

    return FeatAugmented()


def train_torch3(name, D, n_cls, n_tasks, seed, device, epochs, aug="independent"):
    """Same as train_torch (v2) except: model factory build_model3, and aug='shared' draws ONE amplitude-scale
    factor per window and channel for both wrists, so the left/right amplitude ratio is preserved."""
    import torch
    import torch.nn as nn
    set_seed(seed)
    nf = D["Ftr"].shape[1] if uses_feats3(name) else 0
    model = build_model3(name, n_cls, n_tasks, nf).to(device)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    Xtr, ytr, ttr, Ftr = T(D["Xtr"]), T(D["ytr"], torch.long), T(D["ttr"], torch.long), T(D["Ftr"])
    Xva, tva, Fva = T(D["Xva"]), T(D["tva"], torch.long), T(D["Fva"])
    cnt = np.bincount(D["ytr"], minlength=n_cls).astype(float)
    w = T(cnt.sum() / (n_cls * np.maximum(cnt, 1)))
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=HP["label_smoothing"])
    crit_val = nn.CrossEntropyLoss(weight=w.cpu())
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, wait, hist = -1e9, None, 0, []
    bs = HP["batch_size"]
    nw = 1 if aug == "shared" else 2
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr), device=device); tl, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = Xtr[idx]
            xb = xb * (1 + HP["aug_scale"] * (2 * torch.rand(xb.shape[0], nw, 6, 1, device=device) - 1))
            xb = xb + HP["aug_jitter"] * torch.randn_like(xb)
            xb = torch.roll(xb, int(np.random.randint(-HP["aug_shift"], HP["aug_shift"] + 1)), dims=-1)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(xb, ttr[idx], Ftr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(idx); n += len(idx)
        sched.step()
        pv = predict_torch(model, Xva, tva, Fva, device)
        vl = float(crit_val(torch.log(torch.as_tensor(pv).clamp_min(1e-7)), torch.as_tensor(D["yva"])).item())
        _, ys_, ps_ = subject_level(D["sva"], D["yva"], pv)
        score = auc_score(ys_, ps_)
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(n, 1), val_loss=vl, val_subject_auc=score,
                         lr=opt.param_groups[0]["lr"]))
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    pva = predict_torch(model, Xva, tva, Fva, device)
    pte = predict_torch(model, T(D["Xte"]), T(D["tte"], torch.long), T(D["Fte"]), device)
    return model, hist, pva, pte, best


def _save_fold(out_json, rec, msub, y, va, te, pva, pte, w_subj, w_win):
    s_ids, ys, ps = subject_level(msub.subject.values[te], y[te], pte)
    v_ids, yv, pv = subject_level(msub.subject.values[va], y[va], pva)
    np.savez(out_json.replace(".json", "_preds.npz"),
             win_subject=msub.subject.values[te], win_task=msub.task.values[te], win_y=y[te], win_p=pte,
             win_pred=apply_weights(pte, w_win), subj=s_ids, subj_y=ys, subj_p=ps, subj_pred=apply_weights(ps, w_subj),
             val_win_subject=msub.subject.values[va], val_win_task=msub.task.values[va], val_win_y=y[va],
             val_win_p=pva, val_subj=v_ids, val_subj_y=yv, val_subj_p=pv)
    with open(out_json, "w") as f:
        json.dump(rec, f, indent=1)


def run3(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device = {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    X, meta, _ = load_cache(args.out, args.quick)
    tasks_all = sorted(meta.task.unique()); task_id = meta.task.map({t: i for i, t in enumerate(tasks_all)}).values
    epochs = 2 if args.quick else int(os.environ.get("PADS_EPOCHS", HP["max_epochs"]))
    res_dir = os.path.join(args.out, f"quick_{RUNS3}" if args.quick else RUNS3)
    for cls_task in args.tasks:
        m, y_all = task_subset(meta, cls_task)
        idx_all = np.where(m)[0]; msub = meta.iloc[idx_all]; y = y_all[idx_all].astype(int)
        n_cls = len(CLS_TASKS[cls_task]["keep"])
        for seed in args.seeds:
            folds = subject_folds(msub, y, HP["n_folds"], seed)       # identical folds to v2 for the same seed
            for model_name in args.models:
                prep, bands, aug = model_setup(model_name)
                todo = [k for k in range(len(folds)) if not os.path.exists(
                    os.path.join(res_dir, cls_task, model_name, f"seed{seed}_fold{k}.json"))]
                if not todo:
                    continue
                Xd, Fraw, Fnn = prep_data(X, prep, bands)
                Ftree = np.concatenate([Fraw, np.eye(len(tasks_all))[task_id]], 1)
                for k in todo:
                    tr_s, va_s, te_s = folds[k]
                    out_json = os.path.join(res_dir, cls_task, model_name, f"seed{seed}_fold{k}.json")
                    os.makedirs(os.path.dirname(out_json), exist_ok=True)
                    sel = lambda S: np.where(msub.subject.isin(S).values)[0]
                    tr, va, te = sel(tr_s), sel(va_s), sel(te_s)
                    gi = lambda ii: idx_all[ii]
                    t0 = time.time(); val_auc = None
                    if model_name in TREE_MODELS:
                        _, pva, pte = fit_tree(model_name, Ftree[gi(tr)], y[tr], Ftree[gi(va)], Ftree[gi(te)], seed, n_cls)
                        hist, n_params = [], None
                    else:
                        mu, sd = norm_stats(Xd[gi(tr)])
                        cols = feat_cols(model_name)
                        fmu = Fnn[gi(tr)][:, cols].mean(0); fsd = Fnn[gi(tr)][:, cols].std(0) + 1e-6
                        Z = lambda ii: (Xd[gi(ii)] - mu) / sd
                        Fz = lambda ii: np.clip((Fnn[gi(ii)][:, cols] - fmu) / fsd, -10, 10).astype(np.float32)
                        D = dict(Xtr=Z(tr), ytr=y[tr], ttr=task_id[gi(tr)], Ftr=Fz(tr),
                                 Xva=Z(va), yva=y[va], tva=task_id[gi(va)], Fva=Fz(va), sva=msub.subject.values[va],
                                 Xte=Z(te), tte=task_id[gi(te)], Fte=Fz(te))
                        model, hist, pva, pte, val_auc = train_torch3(model_name, D, n_cls, len(tasks_all),
                                                                      seed * 100 + k, device, epochs, aug)
                        n_params = int(sum(p.numel() for p in model.parameters()))
                        if model_name == "hbatcn_rep" and not args.quick:
                            mdir = os.path.join(args.out, MODELS3); os.makedirs(mdir, exist_ok=True)
                            torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, fmu=fmu, fsd=fsd, cols=cols,
                                            tasks=tasks_all, n_cls=n_cls, seed=seed, fold=k),
                                       os.path.join(mdir, f"{cls_task}_hbatcn_rep_seed{seed}_fold{k}.pt"))
                    _, ysv, psv = subject_level(msub.subject.values[va], y[va], pva)
                    w_subj, w_win = tune_weights(ysv, psv), tune_weights(y[va], pva)
                    s_ids, ys, ps = subject_level(msub.subject.values[te], y[te], pte)
                    sp, wp = apply_weights(ps, w_subj), apply_weights(pte, w_win)
                    rec = dict(task=cls_task, model=model_name, seed=seed, fold=k, n_params=n_params,
                               prep=prep, bands=[list(b) for b in bands], aug=aug,
                               train_seconds=time.time() - t0, epochs_run=len(hist), best_val_subject_auc=val_auc,
                               n_train_subjects=len(tr_s), n_val_subjects=len(va_s), n_test_subjects=len(te_s),
                               w_subject=w_subj.tolist(), w_window=w_win.tolist(),
                               subject=compute_metrics(ys, ps, sp), subject_argmax=compute_metrics(ys, ps),
                               window=compute_metrics(y[te], pte, wp), window_argmax=compute_metrics(y[te], pte),
                               history=hist)
                    _save_fold(out_json, rec, msub, y, va, te, pva, pte, w_subj, w_win)
                    log(f"{cls_task:12s} {model_name:18s} seed{seed} fold{k}  subject bal.acc="
                        f"{rec['subject']['balanced_accuracy']:.3f} AUC={rec['subject']['auc']:.3f} "
                        f"({rec['train_seconds']:.0f}s, {len(hist)} ep)")
    log("run3 stage finished")


# ------------------------------------------------------------------------------------------------ valpreds
def valpreds(args):
    """Validation predictions of the saved v2 HBA-TCN models. The v2 notebook ran seeds 0 1 2 in one call, so the
    saved models belong to seed 0; this is verified by reproducing the saved v2 test predictions."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, meta, _ = load_cache(args.out)
    Xd = downsample(X, HP["downsample"]).astype(np.float32)
    Fnn = feat_transform(handcrafted(Xd, FS / HP["downsample"]))
    tasks_all = sorted(meta.task.unique()); task_id = meta.task.map({t: i for i, t in enumerate(tasks_all)}).values
    rows = []
    for cls_task in args.tasks:
        m, y_all = task_subset(meta, cls_task)
        idx_all = np.where(m)[0]; msub = meta.iloc[idx_all]; y = y_all[idx_all].astype(int)
        mf = os.path.join(args.out, MODELS, f"{cls_task}_{PROPOSED}_fold0.pt")
        if not os.path.exists(mf):
            log(f"no saved v2 models for {cls_task}"); continue
        found = None
        for seed in (0, 1, 2):                               # which seed do the saved models belong to?
            folds = subject_folds(msub, y, HP["n_folds"], seed)
            ok = []
            for k, (tr_s, va_s, te_s) in enumerate(folds):
                ck = torch.load(os.path.join(args.out, MODELS, f"{cls_task}_{PROPOSED}_fold{k}.pt"),
                                map_location=device, weights_only=False)
                model = build_model(PROPOSED, ck["n_cls"], len(ck["tasks"]), len(ck["cols"])).to(device)
                model.load_state_dict(ck["state"]); model.eval()
                sel = lambda S: idx_all[np.where(msub.subject.isin(S).values)[0]]
                T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
                prep = lambda gi: (T((Xd[gi] - ck["mu"]) / ck["sd"]), T(task_id[gi], torch.long),
                                   T(np.clip((Fnn[gi][:, ck["cols"]] - ck["fmu"]) / ck["fsd"], -10, 10)))
                gte = sel(te_s)
                pte = predict_torch(model, *prep(gte), device)
                ref = np.load(os.path.join(args.out, RUNS, cls_task, PROPOSED, f"seed{seed}_fold{k}_preds.npz"),
                              allow_pickle=True)
                same = len(ref["win_p"]) == len(pte) and np.allclose(ref["win_p"], pte, atol=2e-3)
                ok.append(same)
                if not same:
                    break
                ri = np.where(msub.subject.isin(va_s).values)[0]; gva = idx_all[ri]
                pva = predict_torch(model, *prep(gva), device)
                v_ids, yv, pv = subject_level(msub.subject.values[ri], y[ri], pva)
                od = os.path.join(args.out, RUNS3, cls_task, "hbatcn_v2"); os.makedirs(od, exist_ok=True)
                np.savez(os.path.join(od, f"seed{seed}_fold{k}_valpreds.npz"), val_win_subject=msub.subject.values[ri],
                         val_win_task=msub.task.values[ri], val_win_y=y[ri], val_win_p=pva,
                         val_subj=v_ids, val_subj_y=yv, val_subj_p=pv,
                         max_abs_diff_test=float(np.abs(ref["win_p"] - pte).max()))
                rows.append(dict(task=cls_task, seed=seed, fold=k, n_val_subjects=len(v_ids),
                                 max_abs_diff_vs_v2_test=float(np.abs(ref["win_p"] - pte).max())))
            if all(ok) and len(ok) == len(folds):
                found = seed; break
        log(f"{cls_task}: saved v2 models " + (f"match seed {found}; validation predictions written"
                                                if found is not None else "did NOT reproduce any seed - check"))
    td = os.path.join(args.out, TABLES3); os.makedirs(td, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(td, "valpreds_check.csv"), index=False)


# ------------------------------------------------------------------------------------------------ diag
def diag(args):
    from scipy import signal
    X, meta, subj = load_cache(args.out)
    td = os.path.join(args.out, TABLES3); os.makedirs(td, exist_ok=True)
    fs = FS / HP["downsample"]
    # (1) the handcrafted features under the two downsampling methods
    log("features: mean-of-pairs vs anti-aliased decimation ...")
    Fm = handcrafted(downsample(X, HP["downsample"]).astype(np.float32), fs)
    Fa = handcrafted(downsample_aa(X, HP["downsample"]), fs)
    Fr = handcrafted(X, FS)                                                  # no downsampling (100 Hz)
    np.savez_compressed(os.path.join(td, "features_three_preprocessings.npz"), F_mean=Fm, F_decimate=Fa, F_100hz=Fr,
                        names=np.array(feature_names()))
    # (2) 1-Hz band-power grid on raw 100 Hz signals, per window, wrist and channel group
    log("band-power grid ...")
    f, P = signal.welch(X - X.mean(-1, keepdims=True), fs=FS, nperseg=256, axis=-1)      # N,2,6,F
    edges = np.arange(0, 21, 1.0)
    rows = []
    for gname, chs in [("gyr", [3, 4, 5]), ("acc", [0, 1, 2])]:
        Pg = P[:, :, chs].sum(2)                                                         # N,2,F
        B = np.stack([Pg[..., (f >= a) & (f < b)].sum(-1) for a, b in zip(edges[:-1], edges[1:])], -1)  # N,2,20
        for w in range(2):
            d = pd.DataFrame(B[:, w], columns=[f"bp_{int(a)}_{int(a) + 1}Hz" for a in edges[:-1]])
            d.insert(0, "wrist", WRISTS[w]); d.insert(0, "sensor", gname)
            d.insert(0, "segment", meta.segment.values); d.insert(0, "task", meta.task.values)
            d.insert(0, "subject", meta.subject.values)
            rows.append(d)
    pd.concat(rows).to_csv(os.path.join(td, "bandpower_grid_1hz.csv.gz"), index=False, float_format="%.6g")
    # (3) vibration cue check on raw recordings (needs the raw PADS folder)
    try:
        root = find_pads_root(args.data_root)
        files = sorted(glob.glob(os.path.join(root, "movement", "timeseries", "*_Relaxed_*Wrist.txt")))[:240] + \
            sorted(glob.glob(os.path.join(root, "movement", "timeseries", "*_Entrainment_*Wrist.txt")))[:240]
        cue = []
        for p in files:
            a = _read_txt(p)
            if len(a) < 2 * WIN:
                continue
            acc = np.linalg.norm(a[:, :3], axis=1); hf = np.abs(np.diff(acc))             # sample-to-sample change
            seg = lambda s, e: float(hf[s:e].mean())
            cue.append(dict(file=os.path.basename(p), n_samples=len(a),
                            w1_first_0_48s=seg(0, CROP), w1_next_1s=seg(CROP, CROP + 100),
                            w2_first_0_48s=seg(WIN, WIN + CROP), w2_next_1s=seg(WIN + CROP, WIN + CROP + 100)))
        pd.DataFrame(cue).to_csv(os.path.join(td, "vibration_cue_check.csv"), index=False)
        log(f"vibration cue check on {len(cue)} two-window recordings written")
    except Exception as e:
        log(f"vibration cue check skipped ({e}) - unzip PADS to --data_root to include it")
    log("diag finished")


# ------------------------------------------------------------------------------------------------ eff3
def eff3(args):
    import pickle
    X, meta, _ = load_cache(args.out)
    Xd = downsample(X, HP["downsample"]).astype(np.float32)
    Fraw = handcrafted(Xd, FS / HP["downsample"])
    tasks_all = sorted(meta.task.unique()); task_id = meta.task.map({t: i for i, t in enumerate(tasks_all)}).values
    Ftree = np.concatenate([Fraw, np.eye(len(tasks_all))[task_id]], 1)
    m, y_all = task_subset(meta, "hc_pd"); idx = np.where(m)[0]; y = y_all[idx].astype(int)
    rows = []
    for name in ["rf_features", "xgb_features"]:
        mod, _, _ = fit_tree(name, Ftree[idx], y, Ftree[idx[:10]], Ftree[idx[:10]], 0, 2)
        try:
            mod.set_params(n_jobs=1)
        except Exception:
            pass
        x1 = Ftree[idx[:1]]; xb = Ftree[idx[:1000]]
        for _ in range(5): mod.predict_proba(x1)
        t0 = time.perf_counter()
        for _ in range(50): mod.predict_proba(x1)
        one = (time.perf_counter() - t0) / 50 * 1000
        t0 = time.perf_counter(); mod.predict_proba(xb); batch = (time.perf_counter() - t0) / len(xb) * 1000
        size = len(pickle.dumps(mod)) / 2 ** 20
        nodes = None
        if name == "rf_features":
            nodes = int(sum(e.tree_.node_count for e in mod.estimators_))
        else:
            try:
                nodes = int(mod.get_booster().trees_to_dataframe().shape[0])
            except Exception:
                pass
        rows.append({"Model": MODEL_LABEL[name], "Serialized size (MB)": round(size, 2), "Tree nodes": nodes,
                     "CPU latency, 1 window, 1 thread (ms)": round(one, 2),
                     "CPU time per window in a batch of 1000, 1 thread (ms)": round(batch, 4)})
    t0 = time.perf_counter(); handcrafted(Xd[:200], FS / HP["downsample"]); fx = (time.perf_counter() - t0) / 200 * 1000
    for r in rows:
        r["Feature extraction (ms/window, CPU)"] = round(fx, 2)
    td = os.path.join(args.out, TABLES3); os.makedirs(td, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(td, "efficiency_tree_models.csv"), index=False)
    log(pd.DataFrame(rows).to_string())


# ------------------------------------------------------------------------------------------------ xai3
def xai3(args):
    """Integrated Gradients for PD vs HC on ALL test windows of every fold, for three model seeds (seed 0 = the v2
    models; seeds 1, 2 = hbatcn_rep) and three reference baselines (zero = training mean, Gaussian noise, 1-s moving
    average). Attribution target = the TRUE class logit; the task embedding is held fixed (not attributed).
    Faithfulness: deletion and insertion curves (top-|IG| raw-signal points vs random points) and group
    permutation importance."""
    import torch
    from scipy import stats
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, meta, _ = load_cache(args.out)
    Xd = downsample(X, HP["downsample"]).astype(np.float32)
    Fnn = feat_transform(handcrafted(Xd, FS / HP["downsample"]))
    fnames = np.array(feature_names())
    tasks_all = sorted(meta.task.unique()); task_id = meta.task.map({t: i for i, t in enumerate(tasks_all)}).values
    cls_task = "hc_pd"
    m, y_all = task_subset(meta, cls_task)
    idx_all = np.where(m)[0]; msub = meta.iloc[idx_all]; y = y_all[idx_all].astype(int)
    td = os.path.join(args.out, TABLES3); os.makedirs(td, exist_ok=True)
    steps = HP["ig_steps"]; fracs = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    kw = max(1, int(1.0 * FS / HP["downsample"]))
    rng = np.random.RandomState(0)
    win_rows, feat_rows, curve_rows, perm_rows = [], [], [], []

    def ig(model, xb, fb, tb, yb, x0, f0):
        tx, tf = torch.zeros_like(xb), torch.zeros_like(fb)
        for a in (torch.arange(steps, device=device) + 0.5) / steps:
            xi = (x0 + a * (xb - x0)).requires_grad_(True); fi = (f0 + a * (fb - f0)).requires_grad_(True)
            o = model(xi, tb, fi).gather(1, yb[:, None]).sum()
            gx, gf = torch.autograd.grad(o, [xi, fi])
            tx += gx; tf += gf
        return ((xb - x0) * tx / steps).detach(), ((fb - f0) * tf / steps).detach()

    def logit_prob(model, xb, fb, tb, yb):
        with torch.no_grad():
            return torch.softmax(model(xb, tb, fb).float(), 1).gather(1, yb[:, None]).squeeze(1)

    for seed in args.seeds:
        folds = subject_folds(msub, y, HP["n_folds"], seed)
        for k, (tr_s, va_s, te_s) in enumerate(folds):
            mf = os.path.join(args.out, MODELS, f"{cls_task}_{PROPOSED}_fold{k}.pt") if seed == 0 else \
                os.path.join(args.out, MODELS3, f"{cls_task}_hbatcn_rep_seed{seed}_fold{k}.pt")
            if not os.path.exists(mf):
                log(f"missing {mf} - skipped"); continue
            ck = torch.load(mf, map_location=device, weights_only=False)
            model = build_model(PROPOSED, ck["n_cls"], len(ck["tasks"]), len(ck["cols"])).to(device)
            model.load_state_dict(ck["state"]); model.eval()
            for p_ in model.parameters():
                p_.requires_grad_(False)
            ri = np.where(msub.subject.isin(te_s).values)[0]; gi = idx_all[ri]
            T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
            Xn = (Xd[gi] - ck["mu"]) / ck["sd"]
            Fz = np.clip((Fnn[gi][:, ck["cols"]] - ck["fmu"]) / ck["fsd"], -10, 10).astype(np.float32)
            tt, yy = task_id[gi], y[ri]
            # ---- group permutation importance (window and subject AUC drop), 5 repeats
            groups = {"Raw signal, left wrist": ("x", 0), "Raw signal, right wrist": ("x", 1),
                      "Raw signal, both wrists": ("x", None),
                      "Features, left wrist": ("f", np.arange(0, NF_W)), "Features, right wrist": ("f", np.arange(NF_W, 2 * NF_W)),
                      "Features, asymmetry indices": ("f", np.arange(2 * NF_W, 2 * NF_W + len(CH) * len(BANDS))),
                      "Features, L-R correlations": ("f", np.arange(2 * NF_W + len(CH) * len(BANDS), 2 * NF_W + NF_BIL)),
                      "Features, all": ("f", np.arange(2 * NF_W + NF_BIL))}
            def predict_all(Xa, Fa):
                return predict_torch(model, T(Xa), T(tt, torch.long), T(Fa), device)
            p_ref = predict_all(Xn, Fz)
            sub = msub.subject.values[ri]
            _, ys0, ps0 = subject_level(sub, yy, p_ref)
            auc_w0, auc_s0 = auc_score(yy, p_ref), auc_score(ys0, ps0)
            for gname, (kind, sel) in groups.items():
                for r in range(5):
                    perm = rng.permutation(len(gi))
                    Xa, Fa = Xn, Fz
                    if kind == "x":
                        Xa = Xn.copy()
                        if sel is None:
                            Xa = Xn[perm]
                        else:
                            Xa[:, sel] = Xn[perm][:, sel]
                    else:
                        Fa = Fz.copy(); Fa[:, sel] = Fz[perm][:, sel]
                    pp = predict_all(Xa, Fa); _, ys_, ps_ = subject_level(sub, yy, pp)
                    perm_rows.append(dict(seed=seed, fold=k, group=gname, rep=r, window_auc_drop=auc_w0 - auc_score(yy, pp),
                                          subject_auc_drop=auc_s0 - auc_score(ys_, ps_)))
            # ---- IG for three baselines, batches of 32 windows
            for i in range(0, len(gi), 32):
                xb, fb = T(Xn[i:i + 32]), T(Fz[i:i + 32]); tb, yb = T(tt[i:i + 32], torch.long), T(yy[i:i + 32], torch.long)
                bases = {"zero": (torch.zeros_like(xb), torch.zeros_like(fb)),
                         "gaussian": (torch.randn_like(xb), torch.zeros_like(fb)),
                         "blur_1s": (torch.nn.functional.avg_pool1d(xb.reshape(-1, 1, xb.shape[-1]), kw, 1, kw // 2,
                                                                     count_include_pad=False)[..., :xb.shape[-1]].reshape(xb.shape),
                                     torch.zeros_like(fb))}
                p1 = logit_prob(model, xb, fb, tb, yb)
                for bname, (x0, f0) in bases.items():
                    igx, igf = ig(model, xb, fb, tb, yb, x0, f0)
                    with torch.no_grad():
                        o1 = model(xb, tb, fb).gather(1, yb[:, None]).squeeze(1)
                        o0 = model(x0, tb, f0).gather(1, yb[:, None]).squeeze(1)
                    tot = igx.sum((1, 2, 3)) + igf.sum(1)
                    comp = ((tot - (o1 - o0)).abs() / (o1 - o0).abs().clamp_min(1e-6)).cpu().numpy()
                    A = igx.abs().cpu().numpy(); Af = igf.abs().cpu().numpy()
                    chan = A.sum(-1).reshape(len(A), 12)
                    for j in range(len(A)):
                        win_rows.append(dict(seed=seed, fold=k, baseline=bname, subject=sub[i + j],
                                             task=meta.task.values[gi[i + j]], y=int(yy[i + j]), p_true=float(p1[j]),
                                             completeness_rel_err=float(comp[j]),
                                             deep_share=float(A[j].sum() / (A[j].sum() + Af[j].sum() + 1e-12)),
                                             **{f"ch_{WRISTS[w]}_{c}": float(chan[j, w * 6 + q])
                                                for w in range(2) for q, c in enumerate(CH)}))
                    Afn = Af / (Af.sum(1, keepdims=True) + 1e-12)
                    feat_rows.append(pd.DataFrame(Afn, columns=fnames[ck["cols"]]).assign(
                        seed=seed, fold=k, baseline=bname, subject=sub[i:i + len(A)], y=yy[i:i + len(A)]))
                    # ---- deletion / insertion on the raw-signal branch (zero baseline only), features kept
                    if bname != "zero":
                        continue
                    flat_rank = np.argsort(-A.reshape(len(A), -1), 1)
                    n_pts = flat_rank.shape[1]
                    for mode in ("deletion", "insertion"):
                        for order in ("ig", "random"):
                            for q in fracs:
                                nq = int(round(q * n_pts))
                                if order == "ig":
                                    top = flat_rank[:, :nq]
                                else:
                                    top = np.stack([rng.permutation(n_pts)[:nq] for _ in range(len(A))])
                                mask = np.zeros((len(A), n_pts), bool)
                                np.put_along_axis(mask, top, True, 1)
                                mk = T(mask.reshape(A.shape))
                                xq = torch.where(mk > 0, torch.zeros_like(xb), xb) if mode == "deletion" else \
                                    torch.where(mk > 0, xb, torch.zeros_like(xb))
                                pq = logit_prob(model, xq, fb, tb, yb).cpu().numpy()
                                for j in range(len(A)):
                                    curve_rows.append((seed, k, mode, order, q, int(yy[i + j]), float(pq[j])))
            log(f"XAI seed{seed} fold{k}: {len(gi)} test windows done")
    W = pd.DataFrame(win_rows); W.to_csv(os.path.join(td, "ig_window_channel_attr.csv.gz"), index=False, float_format="%.6g")
    Fa = pd.concat(feat_rows)
    Fa.groupby(["seed", "baseline", "subject", "y"]).mean(numeric_only=True).drop(columns=["fold"], errors="ignore") \
        .to_csv(os.path.join(td, "ig_subject_feature_share.csv.gz"), float_format="%.6g")
    C = pd.DataFrame(curve_rows, columns=["seed", "fold", "mode", "order", "fraction", "y", "p_true"])
    C.groupby(["seed", "mode", "order", "fraction"]).p_true.agg(["mean", "std", "count"]).reset_index() \
        .to_csv(os.path.join(td, "ig_deletion_insertion_curves.csv"), index=False)
    pd.DataFrame(perm_rows).to_csv(os.path.join(td, "group_permutation_importance.csv"), index=False)
    # quick stability summary (full analysis is done offline)
    chcols = [c for c in W.columns if c.startswith("ch_")]
    Wn = W.copy(); Wn[chcols] = Wn[chcols].div(Wn[chcols].sum(1), axis=0)
    prof = Wn.groupby(["seed", "baseline"])[chcols].mean()
    out = []
    keys = list(prof.index)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            out.append(dict(a=str(keys[a]), b=str(keys[b]),
                            spearman_channel_profile=stats.spearmanr(prof.loc[keys[a]], prof.loc[keys[b]])[0]))
    pd.DataFrame(out).to_csv(os.path.join(td, "ig_channel_profile_agreement.csv"), index=False)
    log("xai3 finished")


# ------------------------------------------------------------------------------------------------ summary3
def summary3(args):
    res_dir = os.path.join(args.out, RUNS3)
    df = load_runs(res_dir)
    if df.empty:
        log("no v3 runs yet"); return
    td = os.path.join(args.out, TABLES3); os.makedirs(td, exist_ok=True)
    rows = []
    for (task, model), g in df.groupby(["task", "model"]):
        r = {"Task": TASK_LABEL[task], "Model": MODEL_LABEL.get(model, model), "model_key": model,
             "Seeds": ",".join(map(str, sorted(g.seed.unique()))), "Folds": len(g)}
        for met in ["balanced_accuracy", "auc", "sensitivity", "specificity", "mcc", "f1", "kappa"]:
            r[f"Subject {met}"] = mean_sd(g[f"subject_{met}"])
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(td, "summary_v3_runs.csv"), index=False)
    df.drop(columns=["history"], errors="ignore").to_csv(os.path.join(td, "all_fold_results_v3.csv"), index=False)
    log(pd.DataFrame(rows)[["Task", "Model", "Seeds", "Folds", "Subject balanced_accuracy", "Subject auc"]].to_string())


# ============================================================================ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prepare", "run", "analyze", "valpreds", "diag", "run3", "xai3", "eff3", "summary3"])
    ap.add_argument("--data_root", default="/content/pads")
    ap.add_argument("--out", default="/content/drive/MyDrive/PADS_Paper3")
    ap.add_argument("--models", nargs="+", default=[PROPOSED])
    ap.add_argument("--tasks", nargs="+", default=list(CLS_TASKS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (45 subjects, 2 epochs)")
    ap.add_argument("--force", action="store_true", help="prepare: rebuild the cache even if it exists")
    a = ap.parse_args()
    if a.models == ["all_baselines"]:
        a.models = BASELINES
    if a.models == ["all_ablations"]:
        a.models = ABLATIONS
    if a.models == ["feat_baselines"]:
        a.models = ["cnn1d_f", "bilstm_f", "transformer_f"]
    {"prepare": prepare, "run": run, "analyze": analyze, "valpreds": valpreds, "diag": diag, "run3": run3,
     "xai3": xai3, "eff3": eff3, "summary3": summary3}[a.stage](a)
