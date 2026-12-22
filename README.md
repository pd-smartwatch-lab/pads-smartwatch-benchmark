# Deep learning versus handcrafted features for smartwatch detection of Parkinson's disease

Code, fold assignments and subject-level out-of-fold predictions for the paper

> Kalathoti R. B., Mohanty S. N. Deep learning versus handcrafted features for smartwatch detection of Parkinson's disease: a subject-level benchmark.

The study compared thirteen models (raw-signal deep encoders, the same encoders with 156 handcrafted features, and feature-only models, including the hybrid HBA-TCN) on the PADS dataset with subject-disjoint five-fold cross-validation repeated over three seeds.

## Data

The PADS dataset (Parkinson's Disease Smartwatch, version 1.0.0) is not redistributed here. Download it from PhysioNet:
https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/

## Repository layout

| Path | Contents |
|---|---|
| `experiments/pads_batcn_v2.py` | Data preparation, handcrafted features, all models, training, main runs (`runs_v2`) and v2 analysis |
| `experiments/pads_batcn_v3.py` | v2 code plus the additional stages: feature-augmented baselines, ablations for seeds 1 and 2, pipeline variants, HBA-TCN replicates, validation predictions, explainability tests, preprocessing checks (`runs_v3`, `tables_v3`) |
| `experiments/PADS_Paper3_Revision_v3.ipynb` | Google Colab notebook for the v3 stages |
| `analysis/paper_analysis.py` | Paired bootstrap and corrected t-tests, calibration, demographic cross-fitting, matched subsets, subtype bootstrap, strata, main tables and benchmark figure |
| `data/fold_assignments.csv` | Train, validation and test participants for every task, seed and fold |
| `results/oof_subject_predictions.csv.gz` | Subject-level test predictions of every model, task, seed and fold (`y` true label, `pred` decision with the validation-selected rule, `p0..p2` class probabilities) |

Labels: 0 = healthy control, 1 = PD, 2 = differential diagnosis. In `pd_dd`, class 0 is DD and class 1 is PD.

## Reproducing the experiments

Python 3.10 or later; see `requirements.txt`. A GPU is recommended for the neural models.

```bash
# 1. parse PADS into a cache (once)
python experiments/pads_batcn_v2.py --stage prepare --data_root /path/to/pads --out OUT
# 2. main runs: HBA-TCN, baselines and seed-0 ablations
python experiments/pads_batcn_v2.py --stage run --out OUT --models hbatcn --seeds 0 1 2
python experiments/pads_batcn_v2.py --stage run --out OUT --models all_baselines --seeds 0 1 2
python experiments/pads_batcn_v2.py --stage run --out OUT --models all_ablations --tasks hc_pd pd_dd --seeds 0
python experiments/pads_batcn_v2.py --stage analyze --out OUT --seeds 0 1 2
# 3. additional runs (see the notebook for the order and expected run time)
python experiments/pads_batcn_v3.py --stage valpreds --out OUT
python experiments/pads_batcn_v3.py --stage diag --out OUT --data_root /path/to/pads
python experiments/pads_batcn_v3.py --stage eff3 --out OUT
python experiments/pads_batcn_v3.py --stage run3 --out OUT --models feat_baselines --seeds 0 1 2
python experiments/pads_batcn_v3.py --stage run3 --out OUT --models all_ablations --tasks hc_pd pd_dd --seeds 1 2
python experiments/pads_batcn_v3.py --stage run3 --out OUT --models hbatcn_aa hbatcn_bandsB hbatcn_symaug --tasks hc_pd pd_dd --seeds 0 1 2
python experiments/pads_batcn_v3.py --stage run3 --out OUT --models hbatcn_rep --tasks hc_pd --seeds 1 2
python experiments/pads_batcn_v3.py --stage run3 --out OUT --models rf_features xgb_features --seeds 0 1 2
python experiments/pads_batcn_v3.py --stage xai3 --out OUT --seeds 0 1 2
# 4. statistics and tables of the paper
python analysis/paper_analysis.py --v2 OUT --v3 OUT --out paper_outputs
```

Finished folds are skipped when a stage is run again, so long runs can be resumed. GPU training is not bit-for-bit deterministic; retraining HBA-TCN for seeds 1 and 2 reproduced the mean PD versus HC balanced accuracy to within 0.1 percentage points.

## Citation

If you use this code, please cite the paper above and the PADS dataset (Varghese et al., npj Parkinson's Disease 10, 9 (2024); PhysioNet, doi:10.13026/m0w9-zx22). A machine-readable citation is in `CITATION.cff`. The archived release is on Zenodo: https://doi.org/10.5281/zenodo.25535758 (all versions; v1.0.0 is 10.5281/zenodo.25535759).

## Licence

Code: MIT licence (see `LICENSE`). Fold assignments and predictions: CC BY 4.0. The PADS data remain under their own PhysioNet licence.
