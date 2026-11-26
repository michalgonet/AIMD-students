import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R7 · From features to a model")


@app.cell
def _():
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(mo.notebook_dir()))
    import radiomics_utils as ru

    return mo, np, pd, plt, ru


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 7 — From features to a prediction model

    **About 40 minutes.**

    We can now turn any ROI into ~70 numbers. In this block we use them for what radiomics is ultimately about: **predicting a clinical outcome**. We will go through the last three steps of the pipeline — feature selection, modelling and validation — and, above all, learn how to **not fool ourselves**. Radiomics has a reputation problem: hundreds of published models showed excellent performance and then failed on new patients. Almost always the reason was one of the mistakes we will reproduce here on purpose.

    ## 7.1 The (simulated) study

    > *A hospital wants to know whether CT radiomics can distinguish **malignant** from **benign** liver lesions. For 120 patients the lesions were segmented and the diagnosis was confirmed by biopsy. Some patients have two lesions. All scans come from scanner A.*

    The lesions are simulated with `ru.make_lesion_dataset` — invented for teaching, so that we know the truth and nobody's privacy is involved. The simulation rules (in `radiomics_utils.py`) are: malignant lesions tend to be a bit larger, more irregular, more heterogeneous and sometimes have a darker necrotic core. **Every property overlaps between the classes**, as in real life, so no single feature separates them perfectly.
    """)
    return


@app.cell
def _(mo, pd, ru):
    with mo.status.spinner("Simulating lesions and extracting features (≈ 5 s)..."):
        cases = ru.make_lesion_dataset(n_patients=120, seed=42, scanner_mix=("A",))
        _rows = []
        for _c in cases:
            _f = ru.extract_features(_c["image"], _c["mask"], (1.0, 1.0, 1.0), bin_width=10)
            _rows.append({"patient_id": _c["patient_id"], "label": _c["label"], **_f})
        study = pd.DataFrame(_rows)
    X = study.drop(columns=["patient_id", "label"])
    y = study["label"].to_numpy()
    groups = study["patient_id"].to_numpy()
    {
        "lesions": len(study),
        "patients": study.patient_id.nunique(),
        "malignant lesions": int(y.sum()),
        "benign lesions": int((y == 0).sum()),
        "features per lesion": X.shape[1],
    }
    return X, cases, groups, study, y


@app.cell
def _(cases, plt):
    _fig, _axs = plt.subplots(2, 8, figsize=(16, 4.4))
    _ben = [c for c in cases if c["label"] == 0][:8]
    _mal = [c for c in cases if c["label"] == 1][:8]
    for _row, (_lst, _name, _col) in enumerate([(_ben, "benign", "green"), (_mal, "malignant", "red")]):
        for _k, _c in enumerate(_lst):
            _axs[_row, _k].imshow(_c["image"][20], cmap="gray", vmin=-20, vmax=110)
            _axs[_row, _k].contour(_c["mask"][20], levels=[0.5], colors=_col, linewidths=0.8)
            _axs[_row, _k].set_title(f"{_name} {_c['patient_id']}", fontsize=8, color=_col)
            _axs[_row, _k].axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Look at the gallery and try to classify the lesions yourself. You will find it hard: some benign lesions are large and patchy, some malignant ones small and smooth. This is a realistic level of difficulty.

    The result of feature extraction is a **table**: one row per lesion, one column per feature, plus the label and the patient ID. This "feature matrix" is the input to all statistics and machine learning that follow.
    """)
    return


@app.cell
def _(study):
    study.head(8).round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The "p ≫ n" problem

    We have about 160 lesions and 71 features. In real studies it is often 100 patients and 1000+ features. When the number of features $p$ approaches or exceeds the number of samples $n$, **it becomes easy to find a combination of features that separates the classes perfectly in your data — purely by chance**. Such a model has learned the noise of this particular dataset and fails on new patients. This is called **overfitting**, and the whole rest of this block is about avoiding it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.2 Looking at one feature at a time: the AUC

    Before building any model, we explore each feature separately. A convenient measure of how well a single feature separates two classes is the **area under the ROC curve (AUC)**.

    **The ROC curve.** Choose a threshold $t$ and call every lesion with feature value > $t$ "malignant". The fraction of malignant lesions correctly flagged is the **sensitivity** (true positive rate); the fraction of benign lesions wrongly flagged is **1 − specificity** (false positive rate). Sliding $t$ from high to low draws the ROC curve from (0, 0) to (1, 1).

    **The AUC** has a beautiful interpretation: *it is the probability that a randomly chosen malignant lesion has a higher feature value than a randomly chosen benign lesion.*
    * AUC = 0.5 — the feature is useless (a coin toss),
    * AUC = 1.0 — perfect separation,
    * AUC < 0.5 — the feature works "backwards" (lower values mean malignant); we report max(AUC, 1 − AUC) to measure separation strength regardless of direction.

    Choose a feature to see its distribution in both classes and its ROC curve:
    """)
    return


@app.cell(hide_code=True)
def _(X, mo):
    feature_pick = mo.ui.dropdown(list(X.columns), value="shape_Sphericity", label="Feature")
    feature_pick
    return (feature_pick,)


@app.cell
def _(X, feature_pick, np, plt, y):
    from sklearn.metrics import roc_auc_score, roc_curve

    _v = X[feature_pick.value].to_numpy()
    _auc = roc_auc_score(y, _v)
    _sign = 1 if _auc >= 0.5 else -1
    _fpr, _tpr, _ = roc_curve(y, _sign * _v)
    _fig, _axs = plt.subplots(1, 2, figsize=(12, 4))
    _axs[0].boxplot([_v[y == 0], _v[y == 1]], tick_labels=["benign", "malignant"])
    _jitter = np.random.default_rng(0)
    for _pos, _cls, _col in [(1, 0, "green"), (2, 1, "red")]:
        _pts = _v[y == _cls]
        _axs[0].scatter(_pos + 0.08 * _jitter.standard_normal(_pts.size), _pts, s=8, alpha=0.5, color=_col)
    _axs[0].set_title(feature_pick.value)
    _axs[1].plot(_fpr, _tpr, lw=2)
    _axs[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    _axs[1].set_xlabel("1 − specificity (false positive rate)")
    _axs[1].set_ylabel("sensitivity (true positive rate)")
    _axs[1].set_title(f"ROC curve, AUC = {max(_auc, 1 - _auc):.3f}" + ("  (lower values = malignant)" if _sign < 0 else ""))
    _fig.tight_layout()
    _fig
    return roc_auc_score, roc_curve


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now compute the AUC and a statistical test (Mann–Whitney U, a non-parametric test comparing the two distributions) for **all** features:
    """)
    return


@app.cell
def _(X, pd, roc_auc_score, y):
    from scipy.stats import mannwhitneyu

    _rows = []
    for _f in X.columns:
        _auc = roc_auc_score(y, X[_f])
        _rows.append(
            {
                "feature": _f,
                "AUC (separation)": max(_auc, 1 - _auc),
                "higher in": "malignant" if _auc >= 0.5 else "benign",
                "p-value": mannwhitneyu(X[_f][y == 1], X[_f][y == 0]).pvalue,
            }
        )
    univariate = pd.DataFrame(_rows).sort_values("AUC (separation)", ascending=False).reset_index(drop=True)
    _n_sig = int((univariate["p-value"] < 0.05).sum())
    _n_bonf = int((univariate["p-value"] < 0.05 / len(univariate)).sum())
    _summary = {
        "features with p < 0.05": _n_sig,
        "features with p < 0.05 / 71 (Bonferroni)": _n_bonf,
        "false positives expected at p < 0.05 if NO feature mattered": round(0.05 * len(univariate), 1),
    }
    univariate.round(4), _summary
    return (univariate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two important lessons here:

    1. **The top single features reach an AUC of about 0.85** — useful, but far from perfect. Look at which families they come from: shape (sphericity, irregularity), intensity-related and texture features. Several of the top features obviously measure *similar things* (e.g. GLCM `Autocorrelation`, `JointAverage` and GLRLM `HighGrayLevelRunEmphasis` all grow when the lesion's gray levels are high), and some are mathematically tied: `Variance` and `StandardDeviation` always have identical AUC, because one is the square of the other and the AUC only depends on the ranking.
    2. **Multiple testing.** With 71 tests at p < 0.05, we would expect about 3–4 "significant" features **even if no feature had any relationship with malignancy**. With 1000 features, ~50. The simplest correction is **Bonferroni**: divide the threshold by the number of tests. In radiomics papers, always ask: "how many features did they test before reporting this one?"
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.3 Redundancy: many features, few independent pieces of information

    We saw in Blocks 2–5 that many features measure similar properties (variance ↔ SD ↔ MAD; volume ↔ energy ↔ non-uniformity; contrast ↔ difference average...). The **correlation matrix** shows this for all pairs. We use the **Spearman** correlation (based on ranks), which captures any monotonic relationship and is robust to outliers. Features are re-ordered so that correlated features sit next to each other (hierarchical clustering).
    """)
    return


@app.cell
def _(X, np, plt):
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    corr = X.corr(method="spearman").fillna(0)
    _dist = 1 - np.abs(corr.to_numpy())
    np.fill_diagonal(_dist, 0)
    _order = leaves_list(linkage(squareform(_dist, checks=False), method="average"))
    _c = corr.iloc[_order, _order]
    _fig, _ax = plt.subplots(figsize=(11, 10))
    _im = _ax.imshow(_c, cmap="RdBu_r", vmin=-1, vmax=1)
    _ax.set_xticks(range(len(_c)), _c.columns, rotation=90, fontsize=5)
    _ax.set_yticks(range(len(_c)), _c.index, fontsize=5)
    _fig.colorbar(_im, fraction=0.03, label="Spearman correlation")
    _ax.set_title("Feature-feature correlation (clustered)")
    _fig.tight_layout()
    _upper = np.abs(corr.to_numpy())[np.triu_indices(len(corr), 1)]
    {"pairs of features": len(_upper), "pairs with |r| > 0.9": int((_upper > 0.9).sum())}, _fig
    return (corr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The red and blue squares along the diagonal are **clusters of features that carry almost the same information**. Dozens of pairs have |r| > 0.9. Including all of them in a model does not add information — it adds instability (the model cannot decide which of two identical features deserves the credit) and increases the risk of overfitting.

    A simple and common **redundancy filter**: go through the features from the best (highest univariate AUC) to the worst, and keep a feature only if its |correlation| with every feature already kept is below a threshold (e.g. 0.9).

    ⚠️ Note that this filter used the AUC, which was computed from the labels of *all* lesions. As you will see in 7.5, any step that looks at the labels must be inside the cross-validation. Here we only use it for exploration.
    """)
    return


@app.cell
def _(corr, univariate):
    def prune_correlated(ranked_features, corr_matrix, threshold=0.9):
        kept = []
        for f in ranked_features:
            if all(abs(corr_matrix.loc[f, k]) < threshold for k in kept):
                kept.append(f)
        return kept

    non_redundant = prune_correlated(univariate["feature"], corr, threshold=0.9)
    {"kept": len(non_redundant), "first 10 kept": non_redundant[:10]}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.4 A first model with honest validation

    **The model.** We use **logistic regression**, the workhorse of medical statistics. It computes a weighted sum of the features, $z = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p$, and converts it to a probability of malignancy with the logistic function $P = 1/(1+e^{-z})$. Two extra ingredients:

    * **Standardisation**: each feature is transformed to mean 0 and standard deviation 1 (z-score). Features have wildly different scales (volume in thousands of mm³, sphericity between 0 and 1); without standardisation the model would treat them unequally.
    * **Regularisation** (parameter `C`): a penalty that keeps the weights $\beta$ small, which reduces overfitting when there are many correlated features. Smaller C = stronger penalty.

    **The validation.** We must estimate performance on lesions *that the model has not seen*. With small datasets we use **k-fold cross-validation**: split the data into 5 parts ("folds"), train on 4, test on the 5th, rotate 5 times, and average. Two rules:

    1. **Split by patient, not by lesion.** Two lesions of the same patient share the patient's biology, scanner, and — here — the label. If one is in the training set and the other in the test set, the model is partly tested on something it has already seen. We use `StratifiedGroupKFold` with `groups = patient_id`: all lesions of a patient go to the same fold, and the class balance is kept similar across folds.
    2. **Every step that learns from data — standardisation, feature selection, model fitting — must be fitted on the training folds only.** In scikit-learn this is guaranteed by putting all steps into a `Pipeline`.
    """)
    return


@app.cell
def _(X, groups, np, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    model_all = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    _scores = cross_val_score(model_all, X, y, groups=groups, cv=cv, scoring="roc_auc")
    {"AUC per fold": np.round(_scores, 3).tolist(), "mean AUC": round(_scores.mean(), 3), "SD": round(_scores.std(), 3)}
    return LogisticRegression, StandardScaler, cv, make_pipeline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The combination of all features gives a cross-validated AUC of about 0.9 — better than the best single feature (≈ 0.85). Notice the **spread between folds**: with only ~32 lesions per test fold, the AUC of a single fold can easily vary by ±0.05. Always report this uncertainty; a single number hides it.

    ## 7.5 The most common mistake: data leakage in feature selection

    A typical radiomics paper does this: *"From 1000 features we selected the 10 most significant ones (p < 0.05) and built a logistic regression model, which achieved an AUC of 0.85 in cross-validation."*

    It sounds reasonable. Let us test that procedure on data where **we know there is nothing to find**: we replace all radiomic features by **2000 columns of pure random noise**, keep the real labels, and apply the procedure.

    * **Wrong way**: select the 10 features most associated with the label using **all** lesions, *then* cross-validate the model on those 10 features.
    * **Right way**: put feature selection **inside** the pipeline, so in each fold the 10 features are selected using the training lesions only.
    """)
    return


@app.cell
def _(LogisticRegression, StandardScaler, cv, groups, make_pipeline, np, y):
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.model_selection import cross_val_score as _cvs

    _rng = np.random.default_rng(0)
    noise = _rng.standard_normal((len(y), 2000))  # 2000 features that contain NO information

    # WRONG: feature selection sees all labels, including the future test folds.
    _top10 = SelectKBest(f_classif, k=10).fit(noise, y).get_support()
    _wrong = _cvs(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), noise[:, _top10], y, groups=groups, cv=cv, scoring="roc_auc"
    )

    # RIGHT: selection is part of the pipeline -> refitted on the training folds only.
    _right_pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(max_iter=5000))
    _right = _cvs(_right_pipe, noise, y, groups=groups, cv=cv, scoring="roc_auc")
    {
        "WRONG: select on all data, then CV — mean AUC": round(_wrong.mean(), 3),
        "RIGHT: selection inside CV — mean AUC": round(_right.mean(), 3),
    }
    return SelectKBest, f_classif


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is the single most important result of this lab. 🚨

    The **wrong** procedure reports an AUC around **0.8 on pure noise**. Among 2000 random columns, a few happen to correlate with the labels in this particular sample. Selecting them with all the labels lets information from the test folds **leak** into the model. The cross-validation then only confirms what the selection already "knew".

    The **right** procedure gives an AUC ≈ **0.5**: the truth — the noise contains nothing.

    The same leakage happens with any data-driven step done before splitting: choosing features by ICC computed together with outcome, removing correlated features using the AUC, tuning hyper-parameters on the full data, oversampling the minority class before splitting, normalising with statistics of the whole dataset (milder, but still leakage)...

    **Rule:** imagine the test patients arrive next year. Anything you could not have done without them must not be done with them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.6 The final model and its out-of-fold predictions

    Now the honest version on the real features: standardise → select the 10 best features (inside CV) → logistic regression. We collect **out-of-fold predictions** — for every lesion, the probability predicted by the model trained *without* that lesion's patient — and draw one ROC curve. Then we pick the usual threshold of 0.5 and compute sensitivity and specificity.
    """)
    return


@app.cell
def _(
    LogisticRegression,
    SelectKBest,
    StandardScaler,
    X,
    cv,
    f_classif,
    groups,
    make_pipeline,
    plt,
    roc_auc_score,
    roc_curve,
    y,
):
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import cross_val_predict

    final_model = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), LogisticRegression(C=0.1, max_iter=5000))
    oof = cross_val_predict(final_model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    _tn, _fp, _fn, _tp = confusion_matrix(y, oof >= 0.5).ravel()
    _fpr, _tpr, _ = roc_curve(y, oof)
    _fig, _ax = plt.subplots(figsize=(5, 4.5))
    _ax.plot(_fpr, _tpr, lw=2, label=f"out-of-fold AUC = {roc_auc_score(y, oof):.3f}")
    _ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    _ax.scatter([_fp / (_fp + _tn)], [_tp / (_tp + _fn)], color="red", zorder=3, label="threshold 0.5")
    _ax.set_xlabel("1 − specificity")
    _ax.set_ylabel("sensitivity")
    _ax.legend()
    _ax.set_title("Cross-validated ROC, scanner A")
    {
        "sensitivity": round(_tp / (_tp + _fn), 3),
        "specificity": round(_tn / (_tn + _fp), 3),
        "accuracy": round((_tp + _tn) / len(y), 3),
        "confusion matrix [[TN, FP], [FN, TP]]": [[int(_tn), int(_fp)], [int(_fn), int(_tp)]],
    }, _fig
    return confusion_matrix, final_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What did the model learn?

    We fit the final pipeline once on all scanner-A lesions (this is the model we would "deploy") and look at which 10 features were selected and their **standardised coefficients**. A positive coefficient means "higher value → more likely malignant". Because the features are standardised, the size of the coefficient is comparable between features.

    Interpret with care: the selected features are correlated with each other, so the weight of each one depends on which others are in the model. Coefficients describe **this model**, not causal biology.
    """)
    return


@app.cell
def _(X, final_model, pd, plt, y):
    final_model.fit(X, y)
    _sel = X.columns[final_model.named_steps["selectkbest"].get_support()]
    _coef = pd.Series(final_model.named_steps["logisticregression"].coef_[0], index=_sel).sort_values()
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.barh(_coef.index, _coef.values, color=["tab:green" if v < 0 else "tab:red" for v in _coef.values])
    _ax.axvline(0, color="k", lw=0.8)
    _ax.set_xlabel("standardised coefficient (red: → malignant, green: → benign)")
    _ax.set_title("Final model fitted on all scanner-A lesions")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.7 External validation: a new hospital, a new scanner

    Cross-validation tells us how the model performs on *new patients from the same population, scanner and protocol*. The real test is an **external validation set**: patients from another hospital, imaged on another scanner. Our partner hospital has **scanner B**, which (as in Block 6) uses a sharper reconstruction with stronger noise. The lesions themselves follow exactly the same biology.

    > **Predict.** The model reached AUC ≈ 0.9 and accuracy ≈ 0.8 in cross-validation. What will happen on scanner B?
    """)
    return


@app.cell
def _(X, confusion_matrix, final_model, mo, pd, roc_auc_score, ru):
    with mo.status.spinner("Simulating the external cohort (scanner B)..."):
        _ext = ru.make_lesion_dataset(n_patients=80, seed=7, scanner_mix=("B",))
        external = pd.DataFrame(
            [{"label": _c["label"], **ru.extract_features(_c["image"], _c["mask"], (1.0, 1.0, 1.0), bin_width=10)} for _c in _ext]
        )
    X_ext, y_ext = external[X.columns], external["label"].to_numpy()
    _p = final_model.predict_proba(X_ext)[:, 1]
    _tn, _fp, _fn, _tp = confusion_matrix(y_ext, _p >= 0.5).ravel()
    {
        "external AUC": round(roc_auc_score(y_ext, _p), 3),
        "external accuracy": round((_tp + _tn) / len(y_ext), 3),
        "sensitivity": round(_tp / (_tp + _fn), 3),
        "specificity": round(_tn / (_tn + _fp), 3),
        "mean predicted probability": round(_p.mean(), 3),
        "true fraction malignant": round(y_ext.mean(), 3),
    }
    return X_ext, y_ext


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A surprising and very instructive result:

    * The **AUC stays high**: the model still *ranks* lesions well — malignant lesions still get higher scores than benign ones.
    * But the **accuracy collapses** to around 50 %, and the specificity to nearly 0: the model calls almost **every** lesion malignant.

    Why? Look at the distribution of a selected feature in both cohorts:
    """)
    return


@app.cell
def _(X, X_ext, final_model, plt, y, y_ext):
    _sel = list(X.columns[final_model.named_steps["selectkbest"].get_support()])
    _show = [f for f in _sel if not f.startswith("shape")][:3]
    _fig, _axs = plt.subplots(1, len(_show), figsize=(5 * len(_show), 3.6))
    for _a, _f in zip(_axs, _show):
        for _data, _lab, _name, _c in [
            (X, y, "A benign", "lightgreen"),
            (X, y, "A malignant", "salmon"),
            (X_ext, y_ext, "B benign", "darkgreen"),
            (X_ext, y_ext, "B malignant", "darkred"),
        ]:
            _cls = 1 if "malignant" in _name else 0
            _a.hist(_data[_f][_lab == _cls], bins=20, alpha=0.5, color=_c, label=_name, density=True)
        _a.set_title(_f, fontsize=9)
        _a.legend(fontsize=7)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On scanner B the whole distribution of texture and dispersion features is **shifted** (more noise → higher variance, higher contrast, higher entropy...). Within scanner B, malignant lesions are still "more heterogeneous" than benign ones — that is why the AUC survives. But the model's threshold was learned on scanner A, so every scanner-B lesion looks "heterogeneous enough" to be malignant.

    This is exactly the kernel effect of Block 6, now breaking a clinical model. In a real deployment it would mean a flood of false positive diagnoses. Possible remedies:

    * **harmonise** features between scanners (e.g. ComBat, or at least standardise each feature within each scanner — you will try this in the homework),
    * use only features that are **robust to the scanner** (high ICC in a phantom or test-retest study),
    * **recalibrate** the model (adjust the threshold / intercept) on a small labelled sample from the new site,
    * train on **multi-scanner data** from the start.

    > **Key point.** A model is not validated until it has been tested on data from a different source. Cross-validation alone is not enough.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.8 Checklist for a trustworthy radiomics study

    Several checklists exist to assess radiomics studies — the **Radiomics Quality Score (RQS)**, **CLEAR** (CheckList for EvaluAtion of Radiomics research) and **TRIPOD** for prediction models in general. The core questions are the ones from this lab:

    1. Is the **acquisition protocol** documented, and were images from different scanners handled (harmonised, or tested for batch effects)?
    2. Is the **segmentation** described, and was its reproducibility (inter-reader) tested?
    3. Are **preprocessing and extraction settings** fully reported, with IBSI-compliant software?
    4. Were **unstable** features removed (ICC, test–retest, phantom)?
    5. Was **redundancy** handled and the number of features kept small relative to the number of patients (a common rule of thumb: ≥ 10 events per feature in the final model)?
    6. Were **all data-driven steps inside the cross-validation** (no leakage), and were **patients** (not lesions) split?
    7. Was the model tested on an **independent external** dataset?
    8. Does the model add value over **simple clinical variables** (e.g. lesion size alone)? A radiomics model with 10 texture features that is no better than the diameter is not useful.
    9. Is the **code and data** available so others can reproduce the result?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 7.**
    Explore features one by one (AUC), but correct for multiple testing.
    Many features are redundant — remove highly correlated ones.
    Cross-validate by patient, and keep every data-driven step (scaling, selection, tuning) inside the pipeline.
    Feature selection outside the CV can produce AUC ≈ 0.8 from pure noise.
    A good cross-validated AUC does not guarantee a working model on another scanner — external validation and harmonisation are essential.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
