import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R6 · Preprocessing and robustness")


@app.cell
def _():
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pydicom
    from scipy import ndimage as ndi

    sys.path.insert(0, str(mo.notebook_dir()))
    import radiomics_utils as ru

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    ct, spacing, masks = ru.load_case(DATA / "radiomics")
    return DATA, ct, masks, mo, ndi, np, pd, plt, pydicom, ru, spacing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 6 — Preprocessing, reproducibility and robustness

    **About 35 minutes.** This block is the most important one for your future practice.

    So far we have calculated features as if they were properties of the *patient*. But a radiomic feature is really a property of **the patient + the scanner + the reconstruction + the segmentation + the software settings**. If we scan the same patient twice, on a different scanner, or let a different radiologist draw the ROI, the features change. Some change a little, some change a lot.

    A feature is only useful as a biomarker if **the differences between patients are much larger than the differences caused by the measurement process**. This block shows you how to check that.

    | Source of variability | Examples | What it changes |
    |---|---|---|
    | **Acquisition** | scanner vendor/model, tube current (dose → noise), contrast phase, patient motion | noise level, intensities |
    | **Reconstruction** | kernel (smooth/sharp), slice thickness, pixel size, iterative reconstruction | noise texture, voxel size, sharpness |
    | **Segmentation** | different readers, different software, manual vs automatic | which voxels are included, especially at the boundary |
    | **Preprocessing** | resampling, interpolation, intensity normalisation, discretisation | the numbers fed into the formulas |
    | **Software** | different implementations / definitions | the formulas themselves (solved by IBSI) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.1 The reconstruction kernel: same object, different features

    The folder `data/phantom_kernels/` (you know it from Lab 1, Block 3) contains **the same scan of a head phantom reconstructed twice** — once with a smooth kernel (`UB`, standard brain) and once with a sharp kernel (`YA`, bone). The raw data from the detectors were identical; only the reconstruction algorithm differs. The phantom contains plastic inserts (cylinders and a cube) of uniform material — there is **no biological texture** in them at all.

    This is the ideal experiment: any difference in features between the two series is caused **only by the reconstruction kernel**.
    """)
    return


@app.cell
def _(DATA, np, pydicom):
    def load_series(folder):
        """Read a DICOM series, sort by z and convert to HU (as in Lab 1)."""
        dss = sorted((pydicom.dcmread(f) for f in folder.glob("*.dcm")), key=lambda d: float(d.ImagePositionPatient[2]))
        vol = np.stack([d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in dss]).astype(np.float32)
        dz = abs(float(dss[1].ImagePositionPatient[2]) - float(dss[0].ImagePositionPatient[2]))
        return vol, (dz, *map(float, dss[0].PixelSpacing)), dss[0].ConvolutionKernel

    smooth, phantom_spacing, smooth_kernel = load_series(DATA / "phantom_kernels" / "smooth_kernel_UB")
    sharp, _, sharp_kernel = load_series(DATA / "phantom_kernels" / "bone_kernel_YA")
    {"shape": smooth.shape, "spacing (dz, dy, dx)": phantom_spacing, "kernels": (smooth_kernel, sharp_kernel)}
    return phantom_spacing, sharp, smooth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To segment the inserts we use simple thresholding on the smooth image (the inserts are ≈ 50–120 HU, surrounded by air inside the skull), keep the 4 largest connected objects, and **erode** them by 2 voxels so that the ROI stays safely away from the edges. Exactly the same masks are used for both kernels.
    """)
    return


@app.cell
def _(ndi, np, smooth):
    _blur = ndi.gaussian_filter(smooth, 1)
    _skull = _blur > 300
    _inside = np.stack([ndi.binary_fill_holes(s) for s in _skull]) & ~ndi.binary_dilation(_skull, iterations=3)
    _lab, _n = ndi.label((_blur > -300) & _inside)
    _sizes = np.bincount(_lab.ravel())[1:]
    insert_masks = [ndi.binary_erosion(_lab == (_i + 1), iterations=2) for _i in np.argsort(_sizes)[::-1][:4]]
    [int(m.sum()) for m in insert_masks]
    return (insert_masks,)


@app.cell
def _(insert_masks, plt, sharp, smooth):
    _z = 10
    _fig, _axs = plt.subplots(1, 3, figsize=(15, 5))
    for _a, _img, _t in zip(_axs[:2], [smooth, sharp], ["smooth kernel (UB)", "sharp kernel (YA)"]):
        _a.imshow(_img[_z, 150:350, 170:370], cmap="gray", vmin=-50, vmax=200)
        for _m in insert_masks:
            _a.contour(_m[_z, 150:350, 170:370], levels=[0.5], colors="lime", linewidths=1)
        _a.set_title(_t)
        _a.axis("off")
    _sel = insert_masks[0]
    _axs[2].hist(smooth[_sel], bins=80, alpha=0.6, label=f"smooth: mean {smooth[_sel].mean():.1f}, SD {smooth[_sel].std():.1f}")
    _axs[2].hist(sharp[_sel], bins=80, alpha=0.6, label=f"sharp: mean {sharp[_sel].mean():.1f}, SD {sharp[_sel].std():.1f}")
    _axs[2].legend(fontsize=8)
    _axs[2].set_title("HU histogram of the largest insert")
    _axs[2].set_xlabel("HU")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The **mean** HU of the insert is practically the same with both kernels — the kernel does not change the average density of a material. But the sharp kernel produces much stronger, finer-grained **noise**: the histogram is several times wider. Now compute all features (except shape — the masks are identical) for the four inserts with both kernels and look at the relative difference:

    $$\text{relative difference} = \frac{\lvert f_{sharp} - f_{smooth}\rvert}{\tfrac{1}{2}\left(\lvert f_{sharp}\rvert + \lvert f_{smooth}\rvert\right)} \times 100\%$$
    """)
    return


@app.cell
def _(insert_masks, pd, phantom_spacing, ru, sharp, smooth):
    _fam = ("firstorder", "glcm", "glrlm", "glszm")
    _diffs = []
    for _m in insert_masks:
        _a = ru.extract_features(smooth, _m, phantom_spacing, bin_width=10, families=_fam)
        _b = ru.extract_features(sharp, _m, phantom_spacing, bin_width=10, families=_fam)
        _diffs.append({k: 200 * abs(_b[k] - _a[k]) / (abs(_a[k]) + abs(_b[k]) + 1e-12) for k in _a})
    kernel_diff = pd.DataFrame(_diffs).mean().sort_values()
    kernel_diff.to_frame("mean relative difference [%]").round(1)
    return (kernel_diff,)


@app.cell
def _(kernel_diff, plt):
    _colors = {"firstorder": "tab:blue", "glcm": "tab:orange", "glrlm": "tab:green", "glszm": "tab:red"}
    _fig, _ax = plt.subplots(figsize=(14, 4))
    _ax.bar(range(len(kernel_diff)), kernel_diff.values, color=[_colors[k.split("_")[0]] for k in kernel_diff.index])
    _ax.set_xticks(range(len(kernel_diff)), [k.split("_", 1)[1] for k in kernel_diff.index], rotation=90, fontsize=7)
    _ax.set_ylabel("relative difference [%]")
    for _fam, _c in _colors.items():
        _ax.bar(0, 0, color=_c, label=_fam)
    _ax.legend()
    _ax.set_title("How much does each feature change between smooth and sharp kernel? (same object, same mask)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is a striking result, and worth discussing carefully:

    * On the left, **Mean**, **Median**, **RootMeanSquared** and **Energy** change by only 1–4 %. They describe the *material*, and the material did not change. (RMS and Energy here are dominated by the mean value of ≈ 100 HU.)
    * On the right, **dispersion** features (variance, range), **entropy**, and practically **all texture features** change by tens of percent, many by more than 100 %. They are measuring the *noise texture created by the reconstruction kernel*, not anything about the object.

    Now imagine a study where hospital A uses a smooth kernel and hospital B a sharp kernel, and hospital B treats sicker patients. A model could easily "discover" that high GLCM contrast predicts poor outcome — when in fact it only recognises hospital B. This is called a **batch effect** or **confounding by scanner**, and it is one of the most common reasons why radiomics models fail on external data.

    **Lesson:** never mix images with different reconstruction kernels without checking (and correcting) the effect on your features. Always record the kernel (`ConvolutionKernel` in the DICOM header).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.2 Voxel size and resampling

    Our CT has voxels of 0.98 × 0.98 × 5 mm. Another patient may have been scanned with 0.7 × 0.7 × 1 mm. Two problems arise:

    1. **Texture compares neighbours.** A "neighbour" is 0.98 mm away in-plane but 5 mm away along z. Neighbours at 5 mm are much less similar than neighbours at 1 mm, so averaging over the 13 directions mixes very different physical scales.
    2. **Different patients, different scales.** A GLCM at distance 1 voxel means "1 mm" in one patient and "0.7 mm" in another.

    The standard solution is to **resample all images to the same (usually isotropic) voxel size** before feature extraction, e.g. 1 × 1 × 1 mm or 2 × 2 × 2 mm. The image is interpolated (linear or B-spline); the **mask must be interpolated with nearest neighbour** (we cannot have "half a voxel inside the mask" — you remember this from Lab 1, Block 7).

    Resampling is not free: **interpolation smooths the image** (it averages neighbouring voxels), which reduces noise and changes texture features. And upsampling from 5 mm to 1 mm invents no new information — it just fills in values between slices.

    > **Predict.** We resample the liver to 2 mm and 5 mm isotropic voxels. Which features will change the most: Mean, Standard deviation, GLCM Contrast, Sphericity?
    """)
    return


@app.cell
def _(ct, masks, pd, ru, spacing):
    _img, _m = ru.crop_to_mask(ct, masks["liver"], pad=2)
    _keys = [
        "shape_MeshVolume",
        "shape_Sphericity",
        "firstorder_Mean",
        "firstorder_StandardDeviation",
        "firstorder_Entropy",
        "glcm_Contrast",
        "glcm_Correlation",
        "glrlm_RunPercentage",
        "glszm_ZonePercentage",
    ]
    _results = {"original 0.98×0.98×5 mm": ru.extract_features(_img, _m, spacing)}
    for _s in [2.0, 5.0]:
        _ri, _rm, _rs = ru.resample(_img, _m, spacing, (_s, _s, _s))
        _results[f"resampled {_s:g} mm isotropic"] = ru.extract_features(_ri, _rm, _rs)
    resampling_table = pd.DataFrame(_results).loc[_keys]
    resampling_table.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * **Volume** barely changes — good, the liver is the same.
    * The **mean** drops by a few HU at 2 mm. Creating new slices between slices that are 5 mm apart mixes liver voxels at the organ boundary with their neighbours (fat, lung); the nearest-neighbour mask still labels them as liver.
    * **Standard deviation** drops: interpolation averages voxels and removes part of the noise.
    * **GLCM contrast, correlation, run/zone percentage** change dramatically, because "one voxel step" now means a different physical distance and the noise has been smoothed.
    * **Sphericity** changes too — the staircase along z (Block 3) looks different on a different grid.

    There is no universally "correct" voxel size. The rule is: **choose one, apply it to every image in the study, and report it**. Comparing features computed at different voxel sizes is like comparing temperatures in °C and °F without converting.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.3 Segmentation variability

    Two radiologists never draw exactly the same outline. Typical differences are 1–2 voxels at the boundary. How much does that matter?

    To study this we need many lesions, so we now introduce the **simulated liver lesions** that we will also use in Block 7. The function `ru.make_lesion` creates a 40 × 40 × 40 mm patch of liver (1 mm voxels) containing one lesion with a random size, irregularity, heterogeneity and noise — and the exact mask of the lesion. They are invented for teaching (no real patients), but they behave like real data in the ways that matter here.
    """)
    return


@app.cell
def _(np, plt, ru):
    _rng = np.random.default_rng(5)
    _fig, _axs = plt.subplots(2, 6, figsize=(15, 6.2), gridspec_kw={"hspace": 0.25})
    for _k in range(6):
        _mal = _k >= 3
        _img, _m = ru.make_lesion(_rng, _mal)
        _axs[0, _k].imshow(_img[20], cmap="gray", vmin=-20, vmax=110)
        _axs[0, _k].set_title("malignant" if _mal else "benign", color="red" if _mal else "green")
        _axs[1, _k].imshow(_img[20], cmap="gray", vmin=-20, vmax=110)
        _axs[1, _k].contour(_m[20], levels=[0.5], colors="yellow")
    for _a in _axs.ravel():
        _a.axis("off")
    _fig.suptitle("Simulated liver lesions (central slice) — top: image, bottom: with the mask")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We simulate three "readers" for 30 lesions:

    * reader 1 draws the mask **1 voxel too small** (binary erosion),
    * reader 2 draws it **exactly**,
    * reader 3 draws it **1 voxel too large** (binary dilation).

    For a lesion with a radius of 8 mm, a 1 mm difference in radius changes the volume by about ±35 %! That is not an exaggeration — inter-reader volume differences of 20–40 % are commonly reported for real tumours.
    """)
    return


@app.cell
def _(ndi, np, ru):
    _rng = np.random.default_rng(2024)
    _fam = ("shape", "firstorder", "glcm", "glrlm", "glszm")
    seg_study = []  # one list of 3 feature dicts (eroded, exact, dilated) per lesion
    for _k in range(30):
        _img, _m = ru.make_lesion(_rng, malignant=bool(_k % 2))
        _readers = [ndi.binary_erosion(_m), _m, ndi.binary_dilation(_m)]
        seg_study.append([ru.extract_features(_img, _r, (1.0, 1.0, 1.0), bin_width=10, families=_fam) for _r in _readers])
    len(seg_study)
    return (seg_study,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.4 Quantifying robustness: the intraclass correlation coefficient (ICC)

    For each feature we now have a table: 30 lesions (rows) × 3 readers (columns). How do we summarise "is this feature reproducible"?

    The relative difference we used for the phantom is intuitive, but it misses something important. Suppose a feature changes by 10 % between readers. Is that a lot? It depends on **how much the feature varies between lesions**: if lesions differ by a factor of 10, a 10 % measurement error is harmless; if all lesions are within ±5 % of each other, a 10 % error destroys all information.

    The **intraclass correlation coefficient** captures exactly this ratio:

    $$\text{ICC} \approx \frac{\text{variance between lesions}}{\text{variance between lesions} + \text{variance between readers} + \text{residual variance}}$$

    * ICC = 1: all readers give the same value → all variance is due to real differences between lesions.
    * ICC = 0: the readers disagree as much as lesions differ → the feature measures the reader, not the lesion.
    * Common interpretation (Koo & Li, 2016): **< 0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good, > 0.9 excellent.** Many radiomics studies keep only features with ICC > 0.75 or > 0.9.

    There are several ICC variants. We use **ICC(2,1)** ("two-way random effects, absolute agreement, single rater"), which treats both lesions and readers as random samples and penalises systematic differences between readers (e.g. reader 3 always draws bigger). It is computed from a two-way analysis of variance; the code is short:
    """)
    return


@app.cell
def _(np):
    def icc_2_1(Y):
        """ICC(2,1) for a matrix Y with n subjects (rows) and k raters / conditions (columns)."""
        Y = np.asarray(Y, dtype=float)
        n, k = Y.shape
        grand = Y.mean()
        ss_rows = k * np.sum((Y.mean(1) - grand) ** 2)  # between subjects
        ss_cols = n * np.sum((Y.mean(0) - grand) ** 2)  # between raters
        ss_err = np.sum((Y - grand) ** 2) - ss_rows - ss_cols  # residual
        msr, msc, mse = ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))
        return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)

    # Sanity check: identical raters -> ICC = 1; a constant offset between raters lowers absolute agreement.
    _subjects = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    {
        "identical raters": round(icc_2_1(np.c_[_subjects, _subjects]), 3),
        "rater 2 = rater 1 + small noise": round(icc_2_1(np.c_[_subjects, _subjects + [0.1, -0.1, 0.05, 0.0, -0.05]]), 3),
        "rater 2 = rater 1 + 2 (offset)": round(icc_2_1(np.c_[_subjects, _subjects + 2]), 3),
    }
    return (icc_2_1,)


@app.cell
def _(icc_2_1, np, pd, seg_study):
    _names = list(seg_study[0][0])
    seg_icc = pd.Series(
        {_f: icc_2_1(np.array([[_r[_f] for _r in _lesion] for _lesion in seg_study])) for _f in _names}
    ).sort_values()
    seg_icc.to_frame("ICC(2,1) segmentation").round(3)
    return (seg_icc,)


@app.cell
def _(plt, seg_icc):
    _colors = {"shape": "tab:purple", "firstorder": "tab:blue", "glcm": "tab:orange", "glrlm": "tab:green", "glszm": "tab:red"}
    _fig, _ax = plt.subplots(figsize=(14, 4.2))
    _ax.bar(range(len(seg_icc)), seg_icc.clip(lower=0).values, color=[_colors[k.split("_")[0]] for k in seg_icc.index])
    _ax.set_xticks(range(len(seg_icc)), [k.split("_", 1)[1] for k in seg_icc.index], rotation=90, fontsize=7)
    for _y, _lbl in [(0.5, "poor"), (0.75, "moderate"), (0.9, "good")]:
        _ax.axhline(_y, color="gray", ls="--", lw=0.8)
        _ax.text(len(seg_icc) - 0.5, _y - 0.05, f"< {_y}: {_lbl}", ha="right", fontsize=8, color="gray")
    for _fam, _c in _colors.items():
        _ax.bar(0, 0, color=_c, label=_fam)
    _ax.legend(loc="upper left")
    _ax.set_ylim(0, 1.02)
    _ax.set_ylabel("ICC(2,1)")
    _ax.set_title("Robustness to a ±1 voxel change of the segmentation (30 simulated lesions)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read this plot:

    * Features at the **right** (ICC > 0.9) are robust to small segmentation differences — the differences between lesions dominate. Here these are the **shape ratios** (elongation, flatness, sphericity), the maximum diameter, and the **minimum / 10th percentile**, which are set by the darkest voxels deep inside the lesion, far from the boundary (they are the same voxels for all three "readers").
    * Features at the **left** (ICC ≈ 0.4–0.6) are dominated by the reader: **dispersion** features (interquartile range, mean absolute deviation, variance, SD) and **local-difference** texture features (GLCM contrast, difference average/variance/entropy, small area emphasis). Why these? When the mask grows by one voxel, it takes in the *partial-volume rim* where the lesion (≈ 35 HU) blends into the brighter liver (≈ 55 HU). These rim voxels add intensity spread and sharp neighbour-to-neighbour differences — exactly what dispersion and contrast features measure. And the true differences in heterogeneity between our lesions are modest, so the reader effect is large in comparison.
    * Notice that **volume has a good ICC (≈ 0.8)** even though it changes by about +37 % and −31 % between readers! The lesions differ in volume much more (from 0.15 mL to 7.4 mL, a 50-fold range), so the ranking of lesions is largely preserved. ICC is always relative to the spread in your population.

    > **A question to the audience.** Why could the same feature have a high ICC in a study of lesions with very different sizes, and a low ICC in a study where all lesions have a similar size?
    >
    > **Answer.** The ICC compares two amounts of variation: how much the lesions differ from each other, and how much the readers differ for the same lesion. The reader error of a feature such as volume is roughly the same in both studies, because it comes from the one-voxel disagreement at the border. But in the first study the lesions differ enormously in size, so this error is small compared with the true differences, and the ICC is high. In the second study all lesions are about the same size, so the same error is comparable to the true differences, and the ICC is low. An ICC is therefore never a property of the feature alone; it is a property of the feature *in a particular population*. An ICC threshold taken from another study cannot be transferred blindly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.5 Filtered images: features at different scales

    Most radiomics studies also compute first-order and texture features on **filtered versions of the image**. The most common filter is the **Laplacian of Gaussian (LoG)**. It first blurs the image with a Gaussian of width σ (removing details smaller than σ), and then computes the Laplacian (the second derivative), which responds strongly to **blobs of size ≈ σ**: dark blobs give positive values, bright blobs negative values, uniform areas ≈ 0.

    By choosing σ (e.g. 1, 2, 3, 4, 5 mm) we can ask "is there texture at a fine scale?" and "is there texture at a coarse scale?" separately. PyRadiomics names such features e.g. `log-sigma-3-0-mm-3D_firstorder_Entropy`. Note that σ is given **in millimetres** and converted to voxels per axis using the spacing — another reason why voxel size matters.

    The other popular family is **wavelet** filtering, which splits the image into 8 combinations of low-pass (L) and high-pass (H) filtering along x, y, z (LLL, LLH, ..., HHH). Together, LoG and wavelets multiply the number of features by about 10–15.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    log_sigma = mo.ui.slider(0.5, 6.0, step=0.5, value=2.0, label="LoG σ [mm]", show_value=True)
    log_sigma
    return (log_sigma,)


@app.cell
def _(ct, log_sigma, masks, ndi, np, plt, spacing):
    _img, _m = ct[:, 40:220, 60:300], masks["liver"][:, 40:220, 60:300]
    _z = int(np.argmax(_m.sum((1, 2))))
    _sig_vox = [log_sigma.value / s for s in spacing]  # sigma in voxels along z, y, x
    _log = ndi.gaussian_laplace(_img.astype(float), sigma=_sig_vox)
    _fig, _axs = plt.subplots(1, 2, figsize=(14, 5))
    _axs[0].imshow(_img[_z], cmap="gray", vmin=-160, vmax=240)
    _axs[0].set_title("original CT")
    _lim = np.percentile(np.abs(_log[_m]), 99)
    _axs[1].imshow(_log[_z], cmap="RdBu_r", vmin=-_lim, vmax=_lim)
    _axs[1].contour(_m[_z], levels=[0.5], colors="k", linewidths=0.8)
    _axs[1].set_title(
        f"LoG σ = {log_sigma.value} mm — inside liver: SD = {_log[_m].std():.2f}, "
        f"range = [{_log[_m].min():.1f}, {_log[_m].max():.1f}]"
    )
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With **small σ** the filtered image is dominated by fine-grained noise. With **larger σ** the noise is averaged away and larger structures appear: vessels inside the liver light up as elongated blobs, and the organ boundaries become prominent. A first-order feature (e.g. standard deviation) of the LoG image inside the liver therefore measures "how much structure is there at scale σ".

    ## 6.6 What can we do about variability?

    1. **Standardise the acquisition** (same protocol, kernel, slice thickness) — the best solution, possible in prospective studies.
    2. **Standardise the preprocessing**: same voxel size, same discretisation, IBSI-compliant software, and **report all settings**.
    3. **Select robust features**: test–retest scans, phantom studies, or segmentation perturbation (as we did) → keep only features with high ICC.
    4. **Harmonise** features from different scanners statistically, e.g. with **ComBat** (originally from genomics), which removes scanner-specific shifts in mean and variance of each feature. Simple per-scanner standardisation is a crude version of this — you will try it in the homework.
    5. **Validate externally**: test the final model on data from another hospital/scanner (Block 7).

    ### Reporting checklist

    Whenever you report radiomic features, state at least: modality and acquisition protocol, reconstruction kernel, slice thickness and pixel spacing, segmentation method, resampling (voxel size, interpolator), intensity normalisation (MRI), discretisation (bin width or bin count), image filters with their parameters, software name and version, and whether it is IBSI compliant.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 6.**
    A radiomic feature measures patient + scanner + reconstruction + segmentation + settings.
    The reconstruction kernel barely changes the mean but strongly changes dispersion and texture features.
    Resample to a common voxel size (nearest neighbour for masks) and always report the preprocessing settings.
    ICC compares the variability between subjects with the variability caused by the measurement; keep features with high ICC.
    Filters (LoG, wavelet) add features at different scales — and multiply the number of features.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
