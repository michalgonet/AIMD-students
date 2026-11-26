import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R1 · What is radiomics?")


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
    return DATA, mo, np, pd, plt, ru


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 1 — What is radiomics?

    **AI in Medical Diagnosis** · about 25 minutes

    In Lab 1 we learned how a medical image is *stored*: DICOM files, Hounsfield units, voxel spacing, patient coordinates and segmentation masks. In this lab we take the next step and ask a different question: **how can we turn an image into numbers that describe a disease, and how can we use those numbers to make predictions?** This is what *radiomics* is about.

    By the end of the lab you should be able to:

    1. explain what a radiomic feature is and where it comes from,
    2. compute the most important feature families (shape, first-order and texture) *by hand* on a tiny example and with code on a real CT,
    3. explain why the same tumour can produce different feature values on a different scanner or with a different segmentation, and how to measure that,
    4. build a small, honest prediction model from radiomic features and recognise the most common mistakes (data leakage, overfitting, lack of external validation).

    | Block | Topic | Time |
    |---|---|---|
    | 1 | What is radiomics? The pipeline and today's data | 25 min |
    | 2 | First-order (histogram) features | 35 min |
    | 3 | Shape features | 30 min |
    | 4 | Discretisation and the gray level co-occurrence matrix (GLCM) | 45 min |
    | 5 | Run-length and size-zone matrices (GLRLM, GLSZM) | 30 min |
    | 6 | Preprocessing, reproducibility and robustness | 35 min |
    | 7 | From features to a prediction model | 40 min |
    | 8 | Habitat imaging: radiomics of tumour subregions | 20 min |
    | 9 | Homework: all the hands-on tasks of this lab | at home |

    Every block follows the same rhythm: an explanation, a tiny example you could do with pen and paper, then the same idea on real data. Whenever you see **Predict**, we stop for a moment and everyone makes a guess *before* we run the next cell; the explanation of the result follows right after it. Guessing first is what makes the result stick.

    Blocks 1–8 are a guided demonstration: we go through them together, and you do not need to write any code during the lab. All the hands-on work is collected in the homework (Block 9), which uses the code shown in Blocks 1–7.

    First, check that your environment has everything this lab needs (two new packages compared with Lab 1: scikit-image and scikit-learn).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, mo):
    import importlib

    _rows, _ok = [], True
    for _name, _why in [
        ("numpy", "arrays and all feature formulas"),
        ("scipy", "filters, connected components, statistics"),
        ("skimage", "marching cubes (surface mesh for shape features)"),
        ("sklearn", "models and cross-validation (Block 7)"),
        ("SimpleITK", "reading the NIfTI CT and masks"),
        ("pydicom", "reading the phantom DICOM series (Block 6)"),
        ("pandas", "feature tables"),
        ("matplotlib", "plots"),
    ]:
        try:
            _v = getattr(importlib.import_module(_name), "__version__", "ok")
            _rows.append({"package": _name, "version": _v, "purpose": _why, "": "✅"})
        except Exception as _e:  # noqa: BLE001
            _ok = False
            _rows.append({"package": _name, "version": type(_e).__name__, "purpose": _why, "": "❌"})
    _data_ok = (DATA / "radiomics" / "ct.nii.gz").exists()
    mo.vstack(
        [
            mo.ui.table(_rows, selection=None, show_column_summaries=False),
            mo.callout(mo.md("Environment ready."), kind="success")
            if (_ok and _data_ok)
            else mo.callout(
                mo.md("Run `uv sync --locked --python 3.12` in the repository folder and check that `data/radiomics/` exists."),
                kind="danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.1 From a picture to numbers

    Imagine a radiologist looking at a liver lesion on CT. Their report might say: *"a 3 cm, irregular, heterogeneous lesion with a hypodense centre"*. Every word in that sentence is a description of the image:

    * **"3 cm"** describes *size*,
    * **"irregular"** describes *shape* (how far the outline is from a smooth ball),
    * **"heterogeneous"** describes the *texture* (how much the intensity varies from voxel to voxel and how it is arranged),
    * **"hypodense centre"** describes *intensity* (the centre is darker, i.e. has lower HU, than the surrounding tissue).

    These descriptions are extremely useful, but they are *qualitative* and *subjective*: two radiologists may disagree whether a lesion is "slightly" or "moderately" heterogeneous, and the human eye can only distinguish a limited number of gray shades.

    **Radiomics** replaces these words by numbers that are calculated by a computer from the voxel values inside a region of interest (ROI). Instead of "irregular" we get *sphericity = 0.62*; instead of "heterogeneous" we get *GLCM contrast = 14.3* or *entropy = 4.1 bits*. Each such number is called a **radiomic feature**. A typical radiomics analysis computes tens to thousands of features for each ROI.

    The central hypothesis of radiomics (Lambin et al. 2012; Gillies, Kinahan & Hricak, *"Images are more than pictures, they are data"*, Radiology 2016) is that **medical images contain information about the underlying biology — cellularity, necrosis, fibrosis, blood supply, genetic mutations — that is not fully used when we only look at them**. Mathematical descriptors can capture subtle patterns that are invisible or hard to put into words, and statistical models can then link these patterns with clinical outcomes.

    Typical questions radiomics tries to answer:

    * **Diagnosis** — is this lung nodule benign or malignant?
    * **Prognosis** — how long is this patient likely to survive, or how likely is a recurrence?
    * **Prediction of treatment response** — will this tumour respond to chemotherapy / radiotherapy / immunotherapy?
    * **Radiogenomics** — does the imaging appearance correlate with a specific gene mutation (e.g. EGFR in lung cancer)?
    * **Quantifying diffuse disease** — how much fat is in the liver, how fibrotic is the lung?

    > **A question to the audience.** A radiologist reports "heterogeneous enhancement". Which properties of the voxel values would you measure to express this as a number?
    >
    > **Answer.** "Heterogeneous" means that the voxel values inside the tumour are not all similar. We can express this in two complementary ways. First, by *how widely the values are spread*, regardless of where they are: the standard deviation, the range between the 10th and 90th percentile, or the entropy of the histogram (Block 2). Second, by *how the values are arranged in space*: whether neighbouring voxels differ a lot (a grainy, patchy tumour) or whether the bright and dark parts form large separate regions (for example a bright rim around a dark necrotic core). This second kind is measured by the texture features (Blocks 4 and 5). Radiomics is, in essence, a long list of such precisely defined measurements.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Radiomics versus deep learning

    You will hear about both, so it is worth clarifying the difference now.

    * In **radiomics** (sometimes called *handcrafted* radiomics), humans decide in advance which features to compute. Each feature has an explicit mathematical formula, e.g. "the average squared difference between neighbouring gray levels". The features are then fed into a classical statistical or machine-learning model (logistic regression, random forest, Cox regression...).
    * In **deep learning**, a convolutional neural network *learns* its own features directly from the pixels, by optimising millions of parameters on a large labelled dataset.

    Radiomics has two big advantages: it works with **small datasets** (tens to hundreds of patients, which is typical in medicine) and every feature has a **meaning** you can explain. Its weaknesses are that the predefined features may miss the important pattern and that the features are very sensitive to how the image was acquired and processed — this is the topic of Block 6. In practice both approaches are used, sometimes together.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.2 The radiomics pipeline

    A radiomics study is always a chain of steps. The diagram below is the "map" for this whole lab — we will come back to it in every block. It is important to understand that **a mistake in any step propagates to the end**: perfect statistics cannot repair a bad segmentation or images acquired with incompatible protocols.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid(
        """
        flowchart LR
            A["1. Image acquisition<br/>CT / MR / PET<br/>protocol, kernel, slice thickness"] --> B["2. Segmentation<br/>ROI mask<br/>manual / semi-auto / AI"]
            B --> C["3. Preprocessing<br/>resampling, intensity<br/>normalisation, discretisation"]
            C --> D["4. Feature extraction<br/>shape, first-order,<br/>texture, filtered"]
            D --> E["5. Feature selection<br/>remove unstable and<br/>redundant features"]
            E --> F["6. Modelling<br/>logistic regression,<br/>random forest, Cox..."]
            F --> G["7. Validation<br/>cross-validation,<br/>external test set"]
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let us walk through the steps once, slowly:

    1. **Image acquisition.** Everything starts with the scanner. The same tumour looks different with a different reconstruction kernel (smooth vs sharp), slice thickness, radiation dose or contrast timing. These choices are stored in the DICOM header (remember Lab 1: `ConvolutionKernel`, `SliceThickness`, `PixelSpacing`...). In a radiomics study we must record them, because they influence the features.
    2. **Segmentation.** We must tell the computer *which voxels* belong to the object we want to describe. The result is a binary mask — exactly the kind of mask we aligned with the CT in Lab 1, Block 7. Segmentation can be manual (a radiologist draws the outline), semi-automatic or fully automatic (an AI model such as TotalSegmentator). Different people draw slightly different outlines, so features computed from the mask inherit this variability.
    3. **Preprocessing.** Before computing features we usually make the images comparable: resample all images to the same voxel size, sometimes normalise intensities (essential for MRI, whose intensities have no absolute unit), and *discretise* the intensities into a small number of gray levels (needed for texture features, Block 4).
    4. **Feature extraction.** We compute the features: *shape* (size and form of the mask), *first-order* (statistics of the intensity histogram), *texture* (spatial arrangement of intensities) and often the same features on *filtered* versions of the image. This easily gives 100–1500 numbers per ROI.
    5. **Feature selection.** Many features are unstable (they change a lot when the image is re-acquired) or redundant (they measure almost the same thing). With few patients and many features, a model will "learn" noise — so we must keep only a small, robust, non-redundant subset.
    6. **Modelling.** A statistical or machine-learning model links the selected features with the outcome (benign/malignant, survival time...).
    7. **Validation.** We must estimate how well the model works on *new* patients: with correct cross-validation and, ideally, on an independent external dataset from another hospital.

    Blocks 2–5 of this lab cover step 4 in depth, Block 6 covers steps 1–3 (what makes features (un)reliable), and Block 7 covers steps 5–7.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.3 Today's data

    Throughout the lab we will use one whole-body CT (the same patient as the capstone of Lab 1) cropped to the chest and upper abdomen, together with **11 organ masks** that were generated automatically with *TotalSegmentator*, a public deep-learning segmentation model. The files are already converted to NIfTI and aligned with each other (we checked this kind of alignment in Lab 1), so we can focus on radiomics.

    * `data/radiomics/ct.nii.gz` — the CT volume in Hounsfield units,
    * `data/radiomics/masks/<organ>.nii.gz` — one binary mask per organ.

    We are using **organs** instead of tumours because they give us many different, well-understood ROIs with clearly different appearance: solid organs (liver, spleen, kidneys), blood-filled structures (heart, aorta) and air-filled lung lobes. This lets us check whether every feature behaves the way we expect. In Block 7 we will switch to (simulated) tumours.

    The helper function `ru.load_case` reads the CT into a numpy array indexed `[z, y, x]` (the same convention as in Lab 1), the voxel spacing `(dz, dy, dx)` in millimetres, and a dictionary of boolean masks.
    """)
    return


@app.cell
def _(DATA, ru):
    ct, spacing, masks = ru.load_case(DATA / "radiomics")
    {
        "CT shape (z, y, x)": ct.shape,
        "voxel spacing (dz, dy, dx) in mm": tuple(round(s, 3) for s in spacing),
        "HU range": (float(ct.min()), float(ct.max())),
        "organs": list(masks),
    }
    return ct, masks, spacing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Notice the voxel spacing: about **0.98 mm × 0.98 mm in-plane, but 5 mm between slices**. The voxels are long, thin bricks, not cubes. Keep this in mind — it will matter for shape features (Block 3) and for texture features, which compare neighbouring voxels (Block 6).

    Use the controls below to browse the CT and the masks. Choose an organ and move through the slices. The selected organ is drawn with a thick outline, all other organs with thin outlines.
    """)
    return


@app.cell(hide_code=True)
def _(ct, masks, mo):
    organ = mo.ui.dropdown(list(masks), value="liver", label="Organ")
    z_slider = mo.ui.slider(0, ct.shape[0] - 1, value=30, label="Axial slice (z)", show_value=True)
    mo.hstack([organ, z_slider], justify="start", gap=2)
    return organ, z_slider


@app.cell(hide_code=True)
def _(ct, masks, np, organ, plt, spacing, z_slider):
    _colors = plt.cm.tab20(np.linspace(0, 1, len(masks)))
    _fig, _axs = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.8, 1]})
    _z = z_slider.value
    _axs[0].imshow(ct[_z], cmap="gray", vmin=-160, vmax=240)
    for _c, (_name, _m) in zip(_colors, masks.items()):
        if _m[_z].any():
            _axs[0].contour(_m[_z], levels=[0.5], colors=[_c], linewidths=3 if _name == organ.value else 0.8)
    _axs[0].set_title(f"Axial slice z = {_z} (soft-tissue window)")
    _y = int(np.argwhere(masks[organ.value])[:, 1].mean())
    _axs[1].imshow(ct[:, _y], cmap="gray", vmin=-160, vmax=240, origin="lower", aspect=spacing[0] / spacing[2])
    _axs[1].contour(masks[organ.value][:, _y], levels=[0.5], colors="red", linewidths=2)
    _axs[1].axhline(_z, color="yellow", lw=1, ls="--")
    _axs[1].set_title(f"Coronal slice through the {organ.value}")
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.4 An ROI is just a list of numbers

    This is the most important idea of the whole block. Once we have a mask, the computer does not "see" an organ — it sees **the list of HU values of all voxels inside the mask**, together with **their positions**. Every radiomic feature is a function that takes this ROI and returns *one single number*.

    * If a feature uses **only the list of values** (and ignores where the voxels are), it is a *first-order* feature — e.g. the mean HU. Block 2.
    * If a feature uses **only the positions** (the mask), it is a *shape* feature — e.g. the volume. Block 3.
    * If a feature uses **values and positions together** — how a voxel's value relates to its neighbours' values — it is a *texture* feature. Blocks 4–5.

    Let us look at the list of values for the selected organ as a histogram. The histogram tells us how many voxels have each HU value.
    """)
    return


@app.cell
def _(ct, masks, organ):
    roi_values = ct[masks[organ.value]]  # boolean indexing: a 1-D array of the HU values inside the mask
    {
        "organ": organ.value,
        "number of voxels": roi_values.size,
        "first 10 values (HU)": roi_values[:10].round(0).tolist(),
    }
    return (roi_values,)


@app.cell(hide_code=True)
def _(organ, plt, roi_values):
    _fig, _ax = plt.subplots(figsize=(9, 3.5))
    _ax.hist(roi_values, bins=120, color="steelblue")
    _ax.axvline(roi_values.mean(), color="red", label=f"mean = {roi_values.mean():.1f} HU")
    _ax.set_xlabel("HU")
    _ax.set_ylabel("number of voxels")
    _ax.set_title(f"Histogram of HU values inside the {organ.value} mask")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > **Predict.** Switch the dropdown above between `liver`, `lung_upper_lobe_left` and `aorta`. Before you look: where will the peak of each histogram be, and which histogram will be the widest? Why are there some lung voxels with values close to 0 HU?

    Now let us compute our first two radiomic features for every organ: the **volume** (a shape feature) and the **mean HU** (a first-order feature). The volume is simply the number of voxels times the volume of one voxel, $V = N \cdot \Delta z\,\Delta y\,\Delta x$ — exactly what we did for the lung and liver masks in Lab 1.
    """)
    return


@app.cell
def _(ct, masks, np, pd, spacing):
    voxel_volume_ml = float(np.prod(spacing)) / 1000  # mm^3 -> mL
    first_table = pd.DataFrame(
        [
            {
                "organ": _name,
                "voxels": int(_m.sum()),
                "volume [mL]": round(_m.sum() * voxel_volume_ml, 1),
                "mean HU": round(float(ct[_m].mean()), 1),
                "median HU": round(float(np.median(ct[_m])), 1),
            }
            for _name, _m in masks.items()
        ]
    )
    first_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table like a radiologist would:

    * The **lung lobes** have a mean around −650 to −750 HU: they are mostly air (−1000 HU) mixed with tissue, vessels and blood. The mean is not −1000 because each voxel averages air and thin tissue walls (*partial volume effect*) and because the mask contains vessels.
    * The **liver** (≈ 55 HU) is brighter than the **spleen** (≈ 40 HU). This is a real clinical rule on non-contrast CT: a healthy liver is slightly denser than the spleen. In *hepatic steatosis* (fatty liver) fat lowers the liver attenuation, and a liver that is darker than the spleen is a classic sign of steatosis. So *"mean liver HU minus mean spleen HU"* is already a simple, clinically used radiomic biomarker!
    * The **heart** and **aorta** contain blood (≈ 35–45 HU without contrast).
    * The **kidneys** are slightly lower (≈ 23 HU) — their masks include parts of the renal pelvis and surrounding fat, which pulls the mean down. Segmentation choices matter.

    > **Key takeaway.** Even the simplest features carry real medical meaning — but only if we know which voxels went into them and how the image was acquired.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.5 The feature families we will meet

    | Family | Uses | Answers the question | Examples | Block |
    |---|---|---|---|---|
    | **Shape** | only the mask | How big is it, and what is its form? | volume, surface area, sphericity, max diameter, elongation | 3 |
    | **First-order** | only the list of voxel values | What intensities are present, and how are they distributed? | mean, median, percentiles, standard deviation, skewness, entropy | 2 |
    | **GLCM** (co-occurrence) | values + pairs of neighbours | How often does gray level *i* sit next to gray level *j*? | contrast, homogeneity, correlation, joint entropy | 4 |
    | **GLRLM** (run length) | values + straight lines | How long are the lines of identical gray level? | short/long run emphasis, run percentage | 5 |
    | **GLSZM** (size zone) | values + connected blobs | How large are the blobs of identical gray level? | small/large area emphasis, zone percentage | 5 |
    | **NGTDM, GLDM** | values + neighbourhoods | How different is a voxel from its neighbourhood? | coarseness, busyness, dependence | 5 (briefly) |
    | **Filtered** | any of the above on a filtered image | Do patterns exist at a particular scale or direction? | LoG σ = 2 mm entropy, wavelet-HLH contrast | 6 |

    The feature names and formulas we use come from **PyRadiomics**, the most widely used open-source radiomics library, and follow the **Image Biomarker Standardisation Initiative (IBSI)**. IBSI is an international effort that published exact mathematical definitions and reference values for about 170 features, because in the early years every software package computed "entropy" or "contrast" slightly differently, and results could not be compared between studies.

    In this lab we implement the features ourselves with numpy, so you can read every line (see `notebooks/radiomics/radiomics_utils.py`). We checked that our implementation gives the same values as PyRadiomics on today's data. In real projects you would usually call PyRadiomics (or another IBSI-compliant tool) directly — but you will understand what it is doing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **In one sentence.** A radiomic feature is a single number, computed by a fixed and published formula from the voxel values inside a region of interest (the mask), that describes one property of that region: its size or form, the distribution of its intensities, or the spatial pattern of its intensities.
    """),
        kind="info",
    )
    return


if __name__ == "__main__":
    app.run()
