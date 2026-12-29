# DefectXAI: An Explainable Software Defect Prediction Approach for Cross-Project Quality Assessment

## Overview

DefectXAI investigates whether a compact neural model with an identity-initialised scaled sigmoid gate can support software defect prediction on previously unseen projects. The study evaluates predictive performance, explanation stability and perturbation sensitivity under a controlled cross-project protocol. The intended application is inspection prioritisation, not automated defect detection or causal diagnosis.

## Research artefacts

| Artefact | Description |
|---|---|
| `DefectXAI_Pipeline.ipynb` | Complete experiment code, with cell outputs cleared for a lightweight repository. |
| `DefectXAI_Final_Pipeline.ipynb` (release asset) | Original executed notebook, preserving recorded outputs, tables and figures. |
| `requirements.txt` | Pinned direct dependencies and notebook tools from the recorded environment. |
| Original training archive (optional) | Saved predictions, configurations, split audits, fitted models, timing records and dataset provenance. |

The repository notebook preserves all 34 code cells from the original experiment; only stored outputs, execution counts and execution metadata were removed. The approximately 112 MiB original executed notebook is retained separately for verification and can be downloaded from the repository Releases section when published. The original December 3 training archive, if included, is a predictive-training checkpoint, not the full attribution-results archive. A separate December 7 run must not be substituted for the results of the reported experiment.

The shared notebook link is [Google Colab](https://colab.research.google.com/drive/1ILJ4sm_hs6RL3aQZVgUIg4BoKb2USkpq?usp=sharing).

## Data

The study uses the cleaned NASA Metrics Data Program (MDP) D″ dataset from the [NASA Defect Dataset repository](https://github.com/klainfo/NASADefectDataset), under the `CleanedData/MDP/D''` directory.

The primary experiment contains 12 nonempty projects, 17,147 modules, 2,924 defective modules and 20 shared software metrics. KC4 is excluded because it contains no observations.

The notebook can download the cleaned ARFF files automatically when internet access is available. Alternatively, download the files into a local directory and set `DATA_DIR` to that directory in the notebook's experiment configuration. Use exactly one ARFF or CSV file per project, including the empty KC4 file. Do not substitute an uncleaned NASA release.

For exact data provenance, retain the recorded dataset manifest and aligned-data checksum:

```text
SHA-256: c29310efc04e4f77bc3b85723cc71672d3c1b28b7293221e4eb2dbb5add40627
```

The notebook also accepts a compatible original data bundle through `INPUT_BUNDLE`. Use this option instead of `DATA_DIR` to reproduce the archived aligned dataset without relying on the current upstream repository revision. Check the dataset provider's distribution terms before redistributing its files.

## Installation

The original experiment ran on Linux x86_64 using Python 3.13.18 and CPU execution with up to four threads. The requirements file records the observed direct dependency versions rather than a complete system-wide lockfile.

From the repository directory, create and activate a Python 3.13 environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows, the equivalent environment activation command is `.venv\Scripts\activate`. The pinned CPU environment is intended to match the recorded Linux run; platform-specific package availability can differ. Package versions were checked against the recorded environment, but a fresh installation on another machine has not been tested.

## Reproducing the experiment

1. Open `DefectXAI_Pipeline.ipynb` in JupyterLab, Kaggle or Google Colab. To review the original recorded outputs without rerunning training, obtain `DefectXAI_Final_Pipeline.ipynb` from the release or the shared notebook link.
2. Install the pinned requirements and restart the notebook kernel if needed.
3. In the experiment configuration, retain the primary settings below. Use the CPU runtime for the closest match to the recorded run.
4. Select the cleaned data source and run the notebook from top to bottom. Predictive training completes before the explanation and reporting stages.
5. Retain the generated training archive, final results archive and configuration records. Review the split audits and dataset checksum before comparing results.

| Setting | Primary experiment |
|---|---|
| Dataset scope | `expanded` |
| Run mode | `full` |
| Validation | Nested leave-one-project-out, with 3 grouped inner folds |
| Optimisation trials | 6 |
| Maximum epochs / patience | 32 / 5 |
| Batch size | 256 |
| Primary seed / additional refit seeds | 42 / 17, 73 |
| Preprocessing | `log_standard` |
| Calibration | Enabled |
| Explanation evaluation | Enabled; 64 modules per target, 24 background samples, 6 SHAP permutation paths, 48 IG intervals |
| Repeated-seed explanations | PC4 only |

The notebook implements the permutation-based SHAP approximation and Integrated Gradients directly, so an external SHAP package is not required. All fitted preprocessing, balancing, model selection, calibration and threshold selection use source projects only. The target project is reserved for outer evaluation. The notebook provides a reduced `smoke` mode for checking execution; smoke-mode results must not be reported as research findings.

## Recorded primary results

The following project-macro means are from the experiment completed on 3 December 2026 (seed 42).

| Model | AP | MCC | F1 | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3197 | 0.2116 | 0.3260 | 0.6335 | 0.7432 |
| Random Forest | 0.3075 | 0.1974 | 0.3234 | 0.6121 | 0.7216 |
| XGBoost | 0.3124 | 0.2288 | 0.3252 | 0.5881 | 0.7446 |
| Plain MLP | 0.3234 | 0.2222 | 0.3283 | 0.6036 | 0.7449 |
| ManualDown | 0.3119 | 0.1982 | 0.3258 | 0.7632 | 0.7233 |
| DefectXAI | 0.3211 | 0.2377 | 0.3439 | 0.5088 | 0.7429 |

DefectXAI achieves the highest observed MCC and F1, but the plain MLP achieves higher AP. The statistical comparisons do not establish overall superiority. The predictive hypothesis (H1) and stability hypothesis (H2) are not met; the masking-based faithfulness hypothesis (H3) receives descriptive support.

## Verification and reproducibility

The notebook exports the dataset manifest, outer and inner split audits, selected configurations, held-out predictions, per-project metrics, package inventory and runtime environment. In the recorded primary experiment, all 36 inner split audits confirmed target exclusion, and saved predictions reproduce the eight reported metrics across 72 project–model combinations.

The supplementary sensitivity analysis excludes 903 matching cross-project target profiles without retraining, leaving 16,244 target modules. This does not replace full overlap-controlled retraining.

Results may vary with hardware, software versions and the upstream data revision. Repeated-seed attribution stability was evaluated on only PC4. The explanations represent model associations, not causal effects or proven practitioner benefits. No independent benchmark replication or deployed-system validation is claimed.
