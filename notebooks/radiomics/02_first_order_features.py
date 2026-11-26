import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R2 · First-order features")


@app.cell
def _():
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(mo.notebook_dir()))
    import radiomics_utils as ru

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    ct, spacing, masks = ru.load_case(DATA / "radiomics")
    return ct, masks, mo, np, pd, plt, ru, spacing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 2 — First-order (histogram) features

    **About 35 minutes.**

    First-order features are the simplest radiomic features, and the easiest to interpret. They describe **the distribution of voxel intensities inside the ROI** — in other words, they summarise the histogram we drew in Block 1. They are called *first-order* because they look at voxels **one at a time**: the value of each voxel is used, but its neighbours are never consulted.

    We will group the features by the question they answer:

    1. **Where** is the histogram? (mean, median, percentiles, minimum, maximum)
    2. **How wide** is it? (variance, standard deviation, range, interquartile range, mean absolute deviation)
    3. **What shape** does it have? (skewness, kurtosis)
    4. **How much "signal"** is there? (energy, total energy, root mean squared)
    5. **How unpredictable** is a voxel value? (entropy, uniformity)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.1 A tiny example you can check by hand

    Below are two tiny "tumours", each made of 5 × 5 = 25 voxels. Imagine they are two lesions on a CT slice, with values in HU. Both have **the same mean**, but you can see immediately that they are different: tumour A is almost uniform, tumour B has bright and dark spots — it is *heterogeneous*.
    """)
    return


@app.cell
def _(np):
    tumour_a = np.array(
        [
            [40, 42, 41, 39, 40],
            [41, 40, 40, 42, 39],
            [39, 41, 40, 40, 41],
            [40, 40, 39, 41, 40],
            [42, 39, 40, 40, 38],
        ],
        dtype=float,
    )
    tumour_b = np.array(
        [
            [10, 80, 30, 60, 20],
            [70, 15, 55, 25, 75],
            [35, 65, 40, 5, 50],
            [20, 45, 70, 30, 60],
            [55, 10, 35, 65, 15],
        ],
        dtype=float,
    )
    {
        "mean A": tumour_a.mean(),
        "mean B": tumour_b.mean(),
        "standard deviation A": round(tumour_a.std(), 2),
        "standard deviation B": round(tumour_b.std(), 2),
    }
    return tumour_a, tumour_b


@app.cell(hide_code=True)
def _(np, plt, tumour_a, tumour_b):
    _fig, _axs = plt.subplots(1, 4, figsize=(15, 3.5))
    for _k, (_name, _t) in enumerate([("A", tumour_a), ("B", tumour_b)]):
        _axs[2 * _k].imshow(_t, cmap="gray", vmin=0, vmax=80)
        for (_i, _j), _v in np.ndenumerate(_t):
            _axs[2 * _k].text(_j, _i, int(_v), ha="center", va="center", color="red", fontsize=8)
        _axs[2 * _k].set_title(f"Tumour {_name}")
        _axs[2 * _k].axis("off")
        _axs[2 * _k + 1].hist(_t.ravel(), bins=np.arange(0, 90, 5), color="steelblue")
        _axs[2 * _k + 1].set_title(f"Histogram of tumour {_name}")
        _axs[2 * _k + 1].set_xlabel("HU")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The **mean** cannot tell these tumours apart (both are 40 HU), but the **standard deviation** can (≈1 HU versus ≈22 HU). This is the whole motivation for radiomics in one example: a single number like the mean HU loses information, and we need several complementary features to describe an ROI.

    ### An important experiment: shuffle the voxels

    Run the next cell. We take tumour B and randomly shuffle the positions of its voxels. The picture changes completely — but **every first-order feature stays exactly the same**, because the *list* of values is the same, only the order is different. Keep this in mind: first-order features cannot distinguish "bright spots scattered randomly" from "one bright half and one dark half". For that we need texture features (Blocks 4–5).
    """)
    return


@app.cell
def _(np, pd, plt, ru, tumour_b):
    _rng = np.random.default_rng(0)
    _shuffled = _rng.permutation(tumour_b.ravel()).reshape(tumour_b.shape)
    _sorted = np.sort(tumour_b.ravel()).reshape(tumour_b.shape)

    _fig, _axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for _a, _img, _title in zip(
        _axs, [tumour_b, _shuffled, _sorted], ["original B", "shuffled B", "sorted B"]
    ):
        _a.imshow(_img, cmap="gray", vmin=0, vmax=80)
        _a.set_title(_title)
        _a.axis("off")
    _fig.tight_layout()

    _full = np.ones_like(tumour_b, dtype=bool)
    _rows = {
        _name: ru.first_order_features(_img, _full, bin_width=10)
        for _name, _img in [("original", tumour_b), ("shuffled", _shuffled), ("sorted", _sorted)]
    }
    _fig, pd.DataFrame(_rows).round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.2 Notation

    We will write the formulas with the same notation as PyRadiomics, so you can look them up later:

    * $\mathbf{X}$ — the set of $N_p$ voxel values inside the ROI (our `roi_values` array),
    * $X(i)$ — the value of voxel $i$,
    * $\bar{X} = \frac{1}{N_p}\sum_i X(i)$ — the mean,
    * $P(k)$ — the histogram after **discretisation**: the fraction of voxels that fall into bin $k$ (more on this in 2.6),
    * $V_{voxel}$ — the volume of one voxel in mm³.

    Below we will use the liver as the running example. Pick another organ at any point and re-run your predictions.
    """)
    return


@app.cell(hide_code=True)
def _(masks, mo):
    fo_organ = mo.ui.dropdown(list(masks), value="liver", label="ROI used in this block")
    fo_organ
    return (fo_organ,)


@app.cell
def _(ct, fo_organ, masks):
    X = ct[masks[fo_organ.value]].astype(float)
    {"organ": fo_organ.value, "N_p (voxels)": X.size}
    return (X,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 Where is the histogram? — location features

    | Feature | Formula | Meaning |
    |---|---|---|
    | **Mean** | $\bar{X}=\frac{1}{N_p}\sum_i X(i)$ | the average intensity, e.g. average density of the tissue |
    | **Median** | the middle value after sorting | the "typical" voxel; half of the voxels are below, half above |
    | **Minimum / Maximum** | smallest / largest value | the extreme voxels |
    | **10th / 90th percentile** | value below which 10 % / 90 % of voxels lie | "almost the minimum / maximum", but ignoring the most extreme 10 % |

    The difference between the mean and the median is one of the most important lessons of statistics, and it is very relevant in radiomics. The mean is pulled by **outliers**; the median and percentiles are **robust**. In medical images outliers are common: a single calcification (≈ 1000 HU), a metal clip, or a few voxels of air or bone that leaked into the mask because the segmentation is slightly too large.

    > **Predict.** We will now add a small "calcification" of a few voxels with 1000 HU to the liver ROI. Which features will change a lot, which only a little: mean, median, maximum, 90th percentile?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    n_calc = mo.ui.slider(0, 3000, step=100, value=0, label="Number of 1000 HU voxels added to the ROI", show_value=True)
    n_calc
    return (n_calc,)


@app.cell
def _(X, n_calc, np, pd):
    X_contaminated = np.concatenate([X, np.full(n_calc.value, 1000.0)])
    pd.DataFrame(
        {
            "original ROI": [X.mean(), np.median(X), *np.percentile(X, [10, 90]), X.max()],
            "with calcification": [
                X_contaminated.mean(),
                np.median(X_contaminated),
                *np.percentile(X_contaminated, [10, 90]),
                X_contaminated.max(),
            ],
        },
        index=["Mean", "Median", "10Percentile", "90Percentile", "Maximum"],
    ).round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the slider and watch the numbers. The **maximum** jumps to 1000 as soon as a single bright voxel is present — it describes *one* voxel and is therefore very unstable. The **mean** grows steadily with the number of bright voxels. The **median** and the **percentiles** barely move until the contamination becomes a large fraction of the ROI.

    **Practical rule:** when you have a choice, prefer robust features (median, percentiles, interquartile range) over extreme ones (minimum, maximum, range), unless the extreme value is exactly what you are interested in. For example, in PET imaging the *maximum* uptake (SUVmax) is used clinically because the most active part of the tumour is what matters — and it is known to be noisy for exactly this reason.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.4 How wide is the histogram? — dispersion features

    These features measure how much the voxel values *differ from each other*, which is the first-order way of expressing "heterogeneity".

    | Feature | Formula | Meaning |
    |---|---|---|
    | **Variance** | $\sigma^2=\frac{1}{N_p}\sum_i (X(i)-\bar{X})^2$ | average squared distance from the mean (unit: HU²) |
    | **Standard deviation** | $\sigma=\sqrt{\sigma^2}$ | the same, back in HU — "typical distance from the mean" |
    | **Range** | $\max(\mathbf{X})-\min(\mathbf{X})$ | distance between the two most extreme voxels (unstable!) |
    | **Interquartile range (IQR)** | $P_{75}-P_{25}$ | width of the middle 50 % of voxels (robust) |
    | **Mean absolute deviation (MAD)** | $\frac{1}{N_p}\sum_i \lvert X(i)-\bar{X}\rvert$ | like the SD, but without squaring — less sensitive to outliers |
    | **Robust MAD (rMAD)** | MAD computed only on voxels between the 10th and 90th percentile | even more robust |

    An important caveat: in CT, the measured spread is the sum of two things — **true biological heterogeneity** of the tissue and **image noise**. A low-dose scan has more noise, so the standard deviation of the *same* liver will be higher. This is the first example of a feature that depends on the acquisition, not only on the patient (Block 6).

    Let us look at the histogram of the selected ROI with these features drawn on it.
    """)
    return


@app.cell
def _(X, fo_organ, np, plt):
    _p10, _p25, _p50, _p75, _p90 = np.percentile(X, [10, 25, 50, 75, 90])
    _fig, _ax = plt.subplots(figsize=(10, 4))
    _ax.hist(X, bins=150, range=(np.percentile(X, 0.5), np.percentile(X, 99.5)), color="lightsteelblue")
    _ax.axvline(X.mean(), color="red", lw=2, label=f"mean = {X.mean():.1f}")
    _ax.axvline(_p50, color="black", lw=2, ls="--", label=f"median = {_p50:.1f}")
    _ax.axvspan(_p25, _p75, color="orange", alpha=0.3, label=f"IQR = {_p75 - _p25:.1f}")
    _ax.axvspan(X.mean() - X.std(), X.mean() + X.std(), color="green", alpha=0.12, label=f"mean ± SD (SD = {X.std():.1f})")
    _ax.axvline(_p10, color="purple", ls=":", label=f"P10 = {_p10:.1f}")
    _ax.axvline(_p90, color="purple", ls=":", label=f"P90 = {_p90:.1f}")
    _ax.set_xlabel("HU")
    _ax.set_title(f"{fo_organ.value}: location and dispersion features (0.5–99.5 % of values shown)")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.5 What shape does the histogram have? — skewness and kurtosis

    Two histograms can have the same mean and the same standard deviation and still look very different. **Skewness** and **kurtosis** describe the *shape*:

    $$\text{Skewness} = \frac{\frac{1}{N_p}\sum_i (X(i)-\bar{X})^3}{\sigma^3} \qquad\qquad \text{Kurtosis} = \frac{\frac{1}{N_p}\sum_i (X(i)-\bar{X})^4}{\sigma^4}$$

    * **Skewness** measures *asymmetry*. Because the deviation is raised to the 3rd power, deviations to the right count as positive and to the left as negative. A symmetric histogram has skewness 0. A long tail to the right (a few very bright voxels) gives **positive** skewness; a long tail to the left (a few dark voxels, e.g. necrosis or fat inside a tumour) gives **negative** skewness.
    * **Kurtosis** measures how *heavy the tails* are, i.e. how much of the variance comes from rare, extreme voxels rather than from many moderate deviations (4th power makes the large deviations dominate). A normal (Gaussian) distribution has kurtosis = **3** with the PyRadiomics definition. (Some software subtracts 3 and reports "excess kurtosis" = 0 for a normal distribution — always check which definition is used!)

    The four synthetic histograms below have **exactly the same mean (40) and standard deviation (10)** — only their shape differs.
    """)
    return


@app.cell
def _(np, plt, ru):
    _rng = np.random.default_rng(1)
    _n = 20000
    _raw = {
        "normal (symmetric)": _rng.normal(0, 1, _n),
        "right-skewed (bright tail)": _rng.gamma(2.0, 1.0, _n),
        "left-skewed (dark tail, e.g. necrosis)": -_rng.gamma(2.0, 1.0, _n),
        "heavy tails (outliers)": _rng.standard_t(4, _n),
    }
    _fig, _axs = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    _ones = np.ones(_n, dtype=bool)
    for _a, (_name, _v) in zip(_axs, _raw.items()):
        _v = 40 + 10 * (_v - _v.mean()) / _v.std()  # force mean 40, SD 10
        _f = ru.first_order_features(_v, _ones)
        _a.hist(_v, bins=80, range=(-20, 100), color="steelblue")
        _a.set_title(f"{_name}\nskew = {_f['Skewness']:.2f}, kurt = {_f['Kurtosis']:.2f}", fontsize=9)
        _a.set_xlabel("HU")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Look at the titles. The normal distribution has skewness ≈ 0 and kurtosis ≈ 3. The gamma-shaped distributions have skewness ≈ +1.4 and −1.4 (a mirror image flips the sign). The t-distribution is symmetric (skew ≈ 0) but has heavy tails, so its kurtosis is well above 3.

    **Clinical intuition.** A tumour with a necrotic (dead, low-density) core contains a group of voxels much darker than the rest. Its histogram gets a tail to the left, so its **skewness becomes negative** — even if the mean barely changes. This is why skewness appears in many radiomics papers on tumour heterogeneity. But note: skewness and kurtosis are computed from 3rd and 4th powers, which makes them sensitive to a few extreme voxels — and therefore to segmentation errors at the boundary of the ROI.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.6 Energy, total energy and RMS

    $$\text{Energy}=\sum_i X(i)^2 \qquad \text{TotalEnergy}=V_{voxel}\sum_i X(i)^2 \qquad \text{RMS}=\sqrt{\frac{1}{N_p}\sum_i X(i)^2}$$

    The name comes from signal processing, where the "energy" of a signal is the sum of its squared values. Three things are important to understand about these features — and they are typical traps:

    1. **They depend on the size of the ROI.** Energy is a *sum* over all voxels, so a bigger organ has a bigger energy even if its tissue is identical. Energy is therefore strongly correlated with volume. (RMS divides by $N_p$ and does not have this problem.)
    2. **They depend on where zero is.** In CT, 0 HU means water. Squaring makes −50 HU and +50 HU contribute the same amount. A liver at 55 HU and a fatty region at −55 HU would have the same energy — the feature cannot distinguish them. In MRI the scale has no physical zero at all.
    3. **Lung regions have a huge energy** simply because their values (≈ −800 HU) are far from zero, not because they contain "a lot of signal".

    Let us verify point 1 on the organs: is energy mostly a measure of volume?
    """)
    return


@app.cell
def _(ct, masks, mo, np, pd, plt, spacing):
    _rows = []
    for _name, _m in masks.items():
        _v = ct[_m].astype(float)
        _rows.append(
            {
                "organ": _name,
                "volume [mL]": _m.sum() * np.prod(spacing) / 1000,
                "Energy": np.sum(_v**2),
                "RMS [HU]": np.sqrt(np.mean(_v**2)),
                "mean HU": _v.mean(),
            }
        )
    energy_table = pd.DataFrame(_rows)
    _solid = energy_table[~energy_table.organ.str.startswith("lung")]
    _fig, _ax = plt.subplots(figsize=(6, 4))
    _ax.scatter(_solid["volume [mL]"], _solid["Energy"])
    for _, _r in _solid.iterrows():
        _ax.annotate(_r.organ, (_r["volume [mL]"], _r["Energy"]), fontsize=8)
    _ax.set_xlabel("volume [mL]")
    _ax.set_ylabel("Energy [HU²]")
    _ax.set_title("Energy grows with volume (solid organs only)")
    _fig.tight_layout()
    mo.vstack([energy_table.round(1), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.7 Entropy and uniformity — and our first contact with discretisation

    Entropy and uniformity come from **information theory**. They do not care about the actual HU values, only about *how the voxels are spread over the histogram bins*:

    $$\text{Entropy} = -\sum_{k} P(k)\,\log_2 P(k) \qquad\qquad \text{Uniformity} = \sum_k P(k)^2$$

    where $P(k)$ is the fraction of voxels in bin $k$.

    **Intuition for entropy.** Imagine I pick a random voxel from the ROI and you must guess which bin it falls into by asking yes/no questions. Entropy (in bits) is the average number of questions you need.
    * If all voxels are in **one** bin, you need 0 questions → entropy = 0 (perfectly predictable, homogeneous).
    * If voxels are spread **equally over 8 bins**, you need 3 questions (2³ = 8) → entropy = 3 bits.
    * The more bins are used and the more evenly, the higher the entropy → "heterogeneous, unpredictable".

    **Uniformity** (also called *energy* of the histogram in some papers — yet another naming trap) is the probability that two randomly picked voxels fall into the same bin. It is 1 for a perfectly homogeneous ROI and small for a heterogeneous one. It is roughly the opposite of entropy.

    ### The catch: we need bins

    To compute $P(k)$ we must first group the continuous HU values into bins — this is called **discretisation**, and it is so important that half of Block 4 is about it. In PyRadiomics the default for CT is a **fixed bin width of 25 HU**: bin 1 covers e.g. [25, 50) HU, bin 2 [50, 75) HU, and so on.

    > **Predict.** If we make the bins narrower (e.g. 5 HU instead of 25 HU), will the entropy of the same liver increase or decrease? Will the standard deviation change?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bin_width = mo.ui.slider(1, 100, value=25, label="Bin width [HU]", show_value=True)
    bin_width
    return (bin_width,)


@app.cell
def _(X, bin_width, fo_organ, np, plt, ru):
    _levels = ru.discretize(X, bin_width=bin_width.value)
    _p = np.bincount(_levels)[1:] / _levels.size
    _p = _p[_p > 0]
    _entropy = -np.sum(_p * np.log2(_p))
    _uniformity = np.sum(_p**2)

    _fig, _ax = plt.subplots(figsize=(10, 3.6))
    _lo = X.min() - (X.min() % bin_width.value)
    _ax.hist(X, bins=np.arange(_lo, X.max() + bin_width.value, bin_width.value), color="teal", edgecolor="white")
    _ax.set_xlim(np.percentile(X, 0.5) - 2 * bin_width.value, np.percentile(X, 99.5) + 2 * bin_width.value)
    _ax.set_xlabel("HU")
    _ax.set_title(
        f"{fo_organ.value}, bin width {bin_width.value} HU → {len(_p)} occupied bins, "
        f"entropy = {_entropy:.2f} bits, uniformity = {_uniformity:.3f}, SD = {X.std():.1f} HU (unchanged)"
    )
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Move the slider. With narrower bins the same voxels are spread over more bins, so **entropy goes up and uniformity goes down** — although the tissue did not change at all! The standard deviation, which is computed on the raw HU values, does not depend on the bins.

    **Consequence:** an entropy value is meaningless unless you report the bin width (or bin count) used to compute it. Two papers reporting "tumour entropy" with different binning cannot be compared. This is a recurring theme in radiomics: *the settings are part of the feature*.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.8 All first-order features at once

    The function `ru.first_order_features(image, mask, voxel_volume, bin_width)` collects all formulas from this block (open `radiomics_utils.py` and find it — it is about 40 lines, and you should now recognise every line). It returns the 19 features that PyRadiomics computes in its `firstorder` class. Let us compute them for all organs.
    """)
    return


@app.cell
def _(ct, masks, np, pd, ru, spacing):
    fo_table = pd.DataFrame(
        {
            _name: ru.first_order_features(ct, _m, voxel_volume=float(np.prod(spacing)), bin_width=25)
            for _name, _m in masks.items()
        }
    ).T
    fo_table.round(2)
    return (fo_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Spend a minute reading the table together. Some observations worth saying out loud:

    * The **lung lobes** have strongly **positive skewness**: most voxels are air-like (−800 to −900 HU), but vessels and airway walls create a long tail towards soft-tissue values. Their **kurtosis** is high for the same reason.
    * The **liver, spleen and kidneys** have skewness much closer to 0 — their histograms are roughly symmetric.
    * The **heart** and **aorta** have strongly **negative skewness** and a huge **kurtosis** (> 30). Their tissue is not strange — the masks simply touch the lungs and the surrounding fat, so a small number of boundary voxels are very dark (−200 to −800 HU). These few voxels create a long left tail. This is a live demonstration of point 2.5: skewness and kurtosis are dominated by a handful of extreme voxels, often at the edge of the segmentation.
    * **Energy** and **TotalEnergy** are enormous for the lungs, as explained in 2.6.
    * **Entropy** is higher for the lungs than for the liver: at a 25 HU bin width the lung voxels spread over many more bins.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 2.**
    First-order features summarise the *histogram* of the ROI and ignore the positions of the voxels (the shuffle experiment).
    Prefer robust features (median, percentiles, IQR) to extreme ones (min, max, range).
    Energy-type features depend on the ROI size and on where zero lies on the intensity scale.
    Entropy and uniformity depend on the discretisation — the bin width must always be reported.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
