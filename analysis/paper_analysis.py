#!/usr/bin/env python3
"""Statistical analyses and figures of the PADS benchmark paper.

Reads the run folders written by experiments/pads_batcn_v2.py (runs_v2) and experiments/pads_batcn_v3.py
(runs_v3, tables_v3) plus pads_subjects.csv, and writes every table and the main figures to --out.

    python analysis/paper_analysis.py --v2 /path/to/PADS_Paper3 --v3 /path/to/PADS_Paper3 --out paper_outputs

Both --v2 and --v3 point to folders that contain runs_v2/ (and pads_subjects.csv, tables_v2/) or runs_v3/
and tables_v3/; with the Colab defaults this is the same folder (MyDrive/PADS_Paper3).
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as M
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

TASKS = ["hc_pd", "pd_dd", "three_class"]
TN = {"hc_pd": "PD vs HC", "pd_dd": "PD vs DD", "three_class": "3-class"}
NAMES = {"cnn1d": "1D-CNN", "bilstm": "BiLSTM", "deepconvlstm": "DeepConvLSTM", "transformer": "Transformer",
         "cnn_transformer": "CNN-Transformer", "abl_no_feats": "BA-TCN", "cnn1d_f": "1D-CNN + F",
         "bilstm_f": "BiLSTM + F", "transformer_f": "Transformer + F", "hbatcn": "HBA-TCN",
         "abl_feats_only": "Feature MLP", "rf_features": "Random forest", "xgb_features": "XGBoost",
         "abl_no_eca": "No ECA", "abl_meanpool": "Mean pooling", "abl_no_asym": "No asymmetry terms",
         "abl_early_fusion": "Early fusion", "abl_left_only": "Left wrist only", "abl_right_only": "Right wrist only",
         "abl_no_task": "No task embedding", "hbatcn_aa": "Anti-aliased decimation",
         "hbatcn_bandsB": "Bands 0.5-4/4-8/8-12 Hz", "hbatcn_symaug": "Shared wrist scaling"}
MAIN = ["cnn1d", "bilstm", "deepconvlstm", "transformer", "cnn_transformer", "abl_no_feats", "cnn1d_f", "bilstm_f",
        "transformer_f", "hbatcn", "abl_feats_only", "rf_features", "xgb_features"]
RNG_SEED = 2026
B = 2000


# ------------------------------------------------------------------------------------------------ loading
def run_dirs(a):
    return [os.path.join(a.v2, "runs_v2"), os.path.join(a.v3, "runs_v3")]


def load_subject_preds(a, task, model, seed):
    """Subject-level test predictions of one model and seed (v2 folder first, then v3)."""
    for base in run_dirs(a):
        fs = sorted(glob.glob(f"{base}/{task}/{model}/seed{seed}_fold*_preds.npz"))
        if fs:
            break
    else:
        return None
    out = []
    for f in fs:
        d = np.load(f, allow_pickle=True)
        k = int(f.split("fold")[1].split("_")[0])
        df = pd.DataFrame({"subject": d["subj"].astype(str), "y": d["subj_y"], "pred": d["subj_pred"], "fold": k})
        for i in range(d["subj_p"].shape[1]):
            df[f"p{i}"] = d["subj_p"][:, i]
        out.append(df)
    return pd.concat(out)


def load_fold_results(a):
    import json
    recs = []
    for base in run_dirs(a):
        for p in glob.glob(f"{base}/*/*/seed*_fold*.json"):
            with open(p) as f:
                r = json.load(f)
            row = {k: r[k] for k in ("task", "model", "seed", "fold")}
            for lvl in ("subject", "window", "subject_argmax"):
                for k, v in r.get(lvl, {}).items():
                    row[f"{lvl}_{k}"] = v
            recs.append(row)
    fr = pd.DataFrame(recs)
    return fr.drop_duplicates(subset=["task", "model", "seed", "fold"], keep="first").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ statistics
def paired(P, FR, task, a, b, seeds=(0, 1, 2), rng=None):
    """Paired participant bootstrap of the BA difference (mean over seeds) and corrected resampled t-test."""
    def stack(m):
        ws = [P[(task, m, s)].set_index("subject").sort_index() for s in seeds]
        return ws[0].y.values, np.stack([w.pred.values for w in ws])
    y, pa = stack(a)
    _, pb = stack(b)
    cls = np.unique(y)
    idx = [np.where(y == c)[0] for c in cls]
    ba = lambda p, ii: np.mean([np.mean(p[:, ii][:, y[ii] == c] == c) for c in cls])
    obs = ba(pa, np.arange(len(y))) - ba(pb, np.arange(len(y)))
    bs = np.empty(B)
    for i in range(B):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in idx])
        bs[i] = ba(pa, ii) - ba(pb, ii)
    g = lambda m: FR[(FR.task == task) & (FR.model == m) & (FR.seed.isin(seeds))].set_index(["seed", "fold"]).subject_balanced_accuracy
    d = (g(a) - g(b)).dropna().values
    n = len(d)
    rho = 0.2 / (0.8 * 0.85)                     # test / training participants per fold
    t = d.mean() / np.sqrt((1 / n + rho) * d.var(ddof=1))
    return dict(task=task, a=a, b=b, dBA=100 * obs, lo95=100 * np.percentile(bs, 2.5), hi95=100 * np.percentile(bs, 97.5),
                lo90=100 * np.percentile(bs, 5), hi90=100 * np.percentile(bs, 95),
                p_boot=min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), dz=d.mean() / d.std(ddof=1),
                p_ct=2 * stats.t.sf(abs(t), n - 1), n_folds=n)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, b=10):
    e = np.linspace(0, 1, b + 1)
    k = np.clip(np.digitize(p, e[1:-1]), 0, b - 1)
    return sum(abs(y[k == i].mean() - p[k == i].mean()) * np.mean(k == i) for i in range(b) if np.any(k == i))


def slope_intercept(y, p):
    z = logit(p)
    sl = sm.Logit(y, sm.add_constant(z)).fit(disp=0).params[1]
    it = sm.GLM(y, np.ones((len(y), 1)), offset=z, family=sm.families.Binomial()).fit().params[0]
    return sl, it


def val_test_folds(a, task, model, seed):
    """Per-fold validation and test subject predictions. HBA-TCN: seed 0 from runs_v2 + valpreds,
    seeds 1-2 from the hbatcn_rep replicate runs."""
    out = []
    for k in range(5):
        if model == "hbatcn" and seed == 0:
            vf = f"{a.v3}/runs_v3/{task}/hbatcn_v2/seed0_fold{k}_valpreds.npz"
            tf = f"{a.v2}/runs_v2/{task}/hbatcn/seed0_fold{k}_preds.npz"
        else:
            m = "hbatcn_rep" if model == "hbatcn" else model
            vf = tf = f"{a.v3}/runs_v3/{task}/{m}/seed{seed}_fold{k}_preds.npz"
        if not (os.path.exists(vf) and os.path.exists(tf)):
            return None
        v, t = np.load(vf, allow_pickle=True), np.load(tf, allow_pickle=True)
        out.append(dict(vs=v["val_subj"].astype(str), vy=v["val_subj_y"], vp=v["val_subj_p"][:, 1],
                        ts=t["subj"].astype(str), ty=t["subj_y"], tp=t["subj_p"][:, 1]))
    return out


# ------------------------------------------------------------------------------------------------ main
def main(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    subj = pd.read_csv(os.path.join(a.v2, "pads_subjects.csv"), dtype={"id": str}).set_index("id")
    subj["male"] = (subj.gender == "male").astype(int)
    FR = load_fold_results(a)
    models = sorted(FR.model.unique())
    P = {}
    for t in TASKS:
        for m in models:
            for s in range(3):
                d = load_subject_preds(a, t, m, s)
                if d is not None:
                    P[(t, m, s)] = d

    # Table 4: mean and SD over the 15 test folds
    mets = ["balanced_accuracy", "auc", "sensitivity", "specificity", "mcc", "kappa", "f1"]
    G = FR.groupby(["task", "model"])
    T = pd.DataFrame({m: G[f"subject_{m}"].mean() for m in mets}).join(
        pd.DataFrame({m + "_sd": G[f"subject_{m}"].std() for m in mets})).join(G.size().rename("n_folds"))
    T.to_csv(os.path.join(a.out, "table4_fold_summary.csv"))

    # Supplementary Table S1: paired comparisons
    fam = []
    for t in TASKS:
        for m in ["cnn1d", "bilstm", "transformer"]:
            fam.append(("features_added", t, m + "_f", m))
        if t != "three_class":
            fam.append(("features_added", t, "hbatcn", "abl_no_feats"))
        for m in ["hbatcn", "cnn1d_f", "bilstm_f", "transformer_f", "xgb_features", "cnn1d", "bilstm", "deepconvlstm",
                  "transformer", "cnn_transformer"]:
            fam.append(("vs_rf", t, m, "rf_features"))
        if t != "three_class":
            for m in ["abl_no_feats", "abl_feats_only", "abl_no_eca", "abl_meanpool", "abl_no_asym", "abl_early_fusion",
                      "abl_left_only", "abl_right_only", "abl_no_task"]:
                fam.append(("ablation", t, m, "hbatcn"))
            for m in ["hbatcn_aa", "hbatcn_bandsB", "hbatcn_symaug"]:
                fam.append(("pipeline", t, m, "hbatcn"))
            for x, y in [("abl_no_task", "abl_no_feats"), ("hbatcn", "abl_no_task"), ("abl_feats_only", "abl_no_feats")]:
                fam.append(("tcn_factorial", t, x, y))
    rows = []
    for f, t, x, y in fam:
        if all((t, m, s) in P for m in (x, y) for s in range(3)):
            r = paired(P, FR, t, x, y, rng=rng)
            r["family"] = f
            rows.append(r)
    PC = pd.DataFrame(rows)
    for (f, t), ix in PC.groupby(["family", "task"]).groups.items():
        PC.loc[ix, "p_boot_holm"] = multipletests(PC.loc[ix, "p_boot"], method="holm")[1]
        PC.loc[ix, "p_ct_holm"] = multipletests(PC.loc[ix, "p_ct"], method="holm")[1]
    PC.to_csv(os.path.join(a.out, "tableS1_paired_comparisons.csv"), index=False)

    # Calibration with Platt scaling fitted on validation participants (Table S6)
    rows, CAL = [], {}
    for t in ["hc_pd", "pd_dd"]:
        for m in ["hbatcn", "rf_features", "xgb_features"]:
            for s in range(3):
                F = val_test_folds(a, t, m, s)
                if F is None:
                    continue
                Y = np.concatenate([f["ty"] for f in F])
                raw = np.concatenate([f["tp"] for f in F])
                pl = np.concatenate([LogisticRegression(C=1.0).fit(logit(f["vp"])[:, None], f["vy"])
                                     .predict_proba(logit(f["tp"])[:, None])[:, 1] for f in F])
                for nm, q in [("raw", raw), ("platt", pl)]:
                    sl, it = slope_intercept(Y, q)
                    CAL[(t, m, s, nm)] = (Y, q)
                    rows.append(dict(task=t, model=m, seed=s, method=nm, brier=M.brier_score_loss(Y, q), ece=ece(Y, q),
                                     slope=sl, intercept=it, auc=M.roc_auc_score(Y, q),
                                     pr_auc_pd=M.average_precision_score(Y, q),
                                     pr_auc_other=M.average_precision_score(1 - Y, 1 - q)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "tableS6_calibration.csv"), index=False)

    # Demographic cross-fitting on validation participants (Table S5)
    DEM = ["age", "male", "height", "weight"]
    rows = []
    for t in ["hc_pd", "pd_dd"]:
        for m in ["hbatcn", "rf_features", "xgb_features"]:
            for s in range(3):
                F = val_test_folds(a, t, m, s)
                if F is None:
                    continue
                Y, Pd, Pc, Ps = [], [], [], []
                for f in F:
                    Xv, Xt = subj.loc[f["vs"], DEM].values, subj.loc[f["ts"], DEM].values
                    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
                    md = mk().fit(Xv, f["vy"])
                    mc = mk().fit(np.c_[Xv, logit(f["vp"])], f["vy"])
                    Y.append(f["ty"]); Ps.append(f["tp"])
                    Pd.append(md.predict_proba(Xt)[:, 1]); Pc.append(mc.predict_proba(np.c_[Xt, logit(f["tp"])])[:, 1])
                Y, Pd, Pc, Ps = map(np.concatenate, (Y, Pd, Pc, Ps))
                rows.append(dict(task=t, model=m, seed=s, auc_demographics=M.roc_auc_score(Y, Pd),
                                 auc_score=M.roc_auc_score(Y, Ps), auc_demographics_score=M.roc_auc_score(Y, Pc)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "tableS5_demographic_crossfit.csv"), index=False)

    # Age/sex-matched subsets
    rows = []
    for t in ["hc_pd", "pd_dd"]:
        w = P[(t, "hbatcn", 0)].set_index("subject")[["y"]].join(subj[["age", "male"]])
        minor, major = w[w.y == 0], w[w.y == 1].copy()
        keep = []
        for sid in np.random.default_rng(0).permutation(minor.index):
            c = major[(major.male == minor.loc[sid, "male"]) & ((major.age - minor.loc[sid, "age"]).abs() <= 3)]
            if len(c):
                j = (c.age - minor.loc[sid, "age"]).abs().idxmin()
                keep += [sid, j]
                major = major.drop(j)
        for m in ["hbatcn", "rf_features", "xgb_features"]:
            ba = [M.balanced_accuracy_score(P[(t, m, s)].set_index("subject").loc[keep].y,
                                            P[(t, m, s)].set_index("subject").loc[keep].pred) for s in range(3)]
            rows.append(dict(task=t, model=m, n_pairs=len(keep) // 2, ba_mean=100 * np.mean(ba), ba_sd=100 * np.std(ba, ddof=1)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "matched_subsets.csv"), index=False)

    # DD subtypes with participant-level bootstrap (Table S7)
    rows, rb = [], np.random.default_rng(7)
    for m in ["hbatcn", "rf_features", "xgb_features"]:
        W = pd.concat([(P[("pd_dd", m, s)].set_index("subject").eval("pred == y")).astype(int).rename(f"s{s}") for s in range(3)], axis=1)
        W["cond"] = subj.loc[W.index, "condition"].values
        for cd, g in W.groupby("cond"):
            v = g[["s0", "s1", "s2"]].values
            mm = v.mean(1)
            bs = [mm[rb.integers(0, len(mm), len(mm))].mean() for _ in range(5000)]
            rows.append(dict(model=m, condition=cd, n=len(v), correct_per_seed=";".join(map(str, v.sum(0))),
                             pct=100 * mm.mean(), lo95=100 * np.percentile(bs, 2.5), hi95=100 * np.percentile(bs, 97.5)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "tableS7_dd_subtypes.csv"), index=False)

    # Age and sex strata (Table S4)
    rows = []
    for t in ["hc_pd", "pd_dd"]:
        for m in ["hbatcn", "rf_features", "xgb_features"]:
            for s in range(3):
                d = P[(t, m, s)].set_index("subject").join(subj[["age", "male"]])
                for nm, mask in [("age < 65", d.age < 65), ("age >= 65", d.age >= 65), ("female", d.male == 0), ("male", d.male == 1)]:
                    h = d[mask]
                    rows.append(dict(task=t, model=m, seed=s, stratum=nm, n=len(h), ba=M.balanced_accuracy_score(h.y, h.pred),
                                     auc=M.roc_auc_score(h.y, h.p1)))
    pd.DataFrame(rows).groupby(["task", "stratum", "model"]).mean(numeric_only=True).drop(columns="seed") \
        .to_csv(os.path.join(a.out, "tableS4_strata.csv"))

    # Figure: benchmark dot plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [(["bilstm", "deepconvlstm", "transformer", "cnn_transformer", "cnn1d", "abl_no_feats"], "#9A9A9A", "o"),
              (["transformer_f", "cnn1d_f", "bilstm_f", "hbatcn"], "#C0392B", "s"),
              (["abl_feats_only", "xgb_features", "rf_features"], "#2E5C8A", "D")]
    order = [m for ms, _, _ in groups for m in ms]
    col = {m: c for ms, c, _ in groups for m in ms}
    mk = {m: k for ms, _, k in groups for m in ms}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    yy = np.arange(len(order))[::-1]
    for ax, t in zip(axs, TASKS):
        for m, y0 in zip(order, yy):
            v = FR[(FR.task == t) & (FR.model == m)].subject_balanced_accuracy.values * 100
            if len(v):
                ax.scatter(v, y0 + np.random.default_rng(1).uniform(-0.18, 0.18, len(v)), s=6, color=col[m], alpha=0.35, lw=0)
                ax.errorbar(v.mean(), y0, xerr=v.std(ddof=1), fmt=mk[m], color=col[m], ms=4.5, lw=1.1)
        ax.axvline(50, color="#BBBBBB", lw=0.7, ls=":")
        ax.set_xlim(30, 95); ax.set_title(TN[t]); ax.set_xlabel("Balanced accuracy (%)")
    axs[0].set_yticks(yy); axs[0].set_yticklabels([NAMES[m] for m in order])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_benchmark.png"), dpi=300); plt.close(fig)
    print("written to", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", required=True, help="folder with runs_v2/, tables_v2/ and pads_subjects.csv")
    ap.add_argument("--v3", required=True, help="folder with runs_v3/ and tables_v3/")
    ap.add_argument("--out", default="paper_outputs")
    main(ap.parse_args())
