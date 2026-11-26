import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="06 · Metadata and de-identification")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    OUTPUTS = (mo.notebook_dir() / ".." / ".." / "outputs").resolve()
    OUTPUTS.mkdir(exist_ok=True)
    return DATA, OUTPUTS, mo, np, pd, plt, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 6 - Metadata for ML and de-identification

    ## 6.1 Build a metadata index

    Read headers without decoding pixels. Group the resulting table by patient, study and series to learn what each row represents. Preserve missing values so you can see where metadata coverage differs across the dataset.

    Choose the row unit to match the question. A file-level table is useful for detecting missing attributes. A series-level summary is better for counting reconstruction protocols without giving long stacks extra weight.

    > **Think it through.** If one patient contributes 200 slices and another contributes 20, how do file counts and patient counts tell different stories?
    """)
    return


@app.cell
def _(DATA, mo, pd, pydicom):
    FIELDS = [
        "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality", "SeriesDescription",
        "Manufacturer", "ManufacturerModelName", "ConvolutionKernel", "SliceThickness", "KVP",
        "Rows", "Columns", "PhotometricInterpretation", "BodyPartExamined",
    ]

    @mo.cache
    def index_dataset(root: str):
        from pathlib import Path

        rows = []
        for f in Path(root).rglob("*"):
            if not f.is_file() or f.suffix in (".gz", ".md", ".png"):
                continue
            try:
                d = pydicom.dcmread(f, stop_before_pixels=True)
            except Exception:  # noqa: BLE001
                continue
            w = {"folder": str(f.parent.relative_to(root))}
            for p in FIELDS:
                v = d.get(p)
                w[p] = str(v) if v is not None else None
            w["TransferSyntax"] = d.file_meta.TransferSyntaxUID.name
            w["PixelSpacing"] = str(list(map(float, d.PixelSpacing))) if "PixelSpacing" in d else None
            rows.append(w)
        return pd.DataFrame(rows)

    with mo.status.spinner("Indexing the dataset…"):
        dataset = index_dataset(str(DATA))
    mo.ui.table(dataset, page_size=8)
    return (dataset,)


@app.cell
def _(dataset):
    (
        dataset.groupby(["folder", "Modality", "SeriesDescription", "Manufacturer", "ConvolutionKernel"], dropna=False)
        .size()
        .rename("files")
        .reset_index()
        .sort_values("folder")
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.2 Reconstruction kernels and domain shift

    Use the phantom to compare a smooth reconstruction and a sharp reconstruction. Keep the slice and display settings fixed. Inspect a boundary and a uniform region in both.

    A sharp kernel emphasises rapid intensity changes. This can make edges clearer and increase variation in a uniform region. Compare the same region and window in both images so the display settings do not drive the comparison.

    > **Predict.** Which reconstruction will have the steeper edge? Where would you compare noise?
    """)
    return


@app.cell
def _(DATA, np, plt, pydicom):
    def _hu(f):
        d = pydicom.dcmread(f)
        return d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept), d

    _a, _da = _hu(sorted((DATA / "phantom_kernels" / "smooth_kernel_UB").glob("*.dcm"))[10])
    _b, _db = _hu(sorted((DATA / "phantom_kernels" / "bone_kernel_YA").glob("*.dcm"))[10])
    _roi = (slice(290, 310), slice(190, 210))

    _fig, _axs = plt.subplots(2, 3, figsize=(15, 9))
    for _c, (_img, _d) in enumerate([(_a, _da), (_b, _db)]):
        _axs[0, _c].imshow(_img, cmap="gray", vmin=-1100, vmax=-850)
        _axs[0, _c].add_patch(plt.Rectangle((190, 290), 20, 20, fill=False, ec="red"))
        _axs[0, _c].set_title(f"kernel {_d.ConvolutionKernel}: noise σ = {_img[_roi].std():.1f} HU\n(narrow window highlights noise)")
        _axs[0, _c].axis("off")
        _axs[1, _c].imshow(_img[200:330, 40:170], cmap="gray", vmin=-1000, vmax=1000)
        _axs[1, _c].set_title("bone edge detail")
        _axs[1, _c].axis("off")
    _axs[0, 2].hist(_a[_roi].ravel(), bins=40, alpha=0.6, label="UB (smooth)")
    _axs[0, 2].hist(_b[_roi].ravel(), bins=40, alpha=0.6, label="YA (bone)")
    _axs[0, 2].legend()
    _axs[0, 2].set_title("HU distribution in an air ROI inside the phantom")
    _axs[1, 2].plot(np.arange(60, 140), _a[256, 60:140], label="UB")
    _axs[1, 2].plot(np.arange(60, 140), _b[256, 60:140], label="YA")
    _axs[1, 2].legend()
    _axs[1, 2].set_title("profile across the bone edge (row 256)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    A model can pick up changes in texture caused by the reconstruction kernel. Suggest an evaluation that compares performance by kernel while keeping patients separate.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.3 Prevent patient leakage

    Slices from one patient share anatomy. A random split by image can put related slices in both sets and make test performance look better than it would on new patients.

    Split by patient before fitting preprocessing that learns from data. Fit normalization statistics on training data and apply them to the other splits. Otherwise test cases can influence the pipeline before evaluation.

    **Worked example.** Patient A has ten slices and patient B has two. Holding out B gives half the patients and one sixth of the slices. Choose the unit your estimate should generalize to.
    """)
    return


@app.cell
def _(np, pd):
    _rng = np.random.default_rng(0)
    images = pd.DataFrame(
        [
            {"PatientID": f"P{p:03d}", "SeriesInstanceUID": f"S{p:03d}-{s}"}
            for p in range(40)
            for s in range(_rng.integers(1, 9))
        ]
    )
    _test = images.sample(frac=0.2, random_state=0)
    _train = images.drop(_test.index)
    _overlap = set(_train.PatientID) & set(_test.PatientID)
    {
        "series count": len(images),
        "patients": images.PatientID.nunique(),
        "Random split by series: patients in both sets": len(_overlap),
        "share of test patients also seen during training": f"{len(_overlap) / _test.PatientID.nunique():.0%}",
    }
    return (images,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6.1 - Split by patient

    Complete `split_by_patient` by sampling unique patient IDs using the requested seed and selecting whole groups. Check disjoint patient IDs, full row coverage and reproducibility with the same seed. Report both patient and row fractions.

    > **Think it through.** When might a patient-level split still leave a site-specific shortcut?
    """)
    return


@app.cell
def _(np):
    def split_by_patient(df, test_fraction=0.2, seed=0):
        # TODO
        return df, df.iloc[:0]
    return (split_by_patient,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6.4 De-identify the supplied teaching files

    Inspect the example before editing it. Identifying information can occur in standard fields, free text, private and nested elements, and burned-in pixel annotations. UIDs also link related instances. A consistent remapping must preserve the relationships you need.

    Audit headers and pixels as separate sources of identifying information. Use a shared UID map for objects that must remain linked. A successful read-back checks file integrity and selected substitutions. Inspect the image for burned-in text as well.

    > **Predict.** If you delete `PatientName`, where could the same name still be visible?
    """)
    return


@app.cell
def _(DATA, pydicom):
    source_files = [pydicom.dcmread(f) for f in sorted((DATA / "dirty").glob("*.dcm"))]

    def text_elements(ds):
        """Yield text elements, including nested and private elements."""
        for el in ds.iterall():
            if el.VR in ("PN", "LO", "SH", "LT", "ST", "UT", "DA", "DT", "TM", "AS", "CS", "UI", "UC") and el.value not in (None, ""):
                yield el

    [
        {"tag": str(el.tag), "display_name": el.name, "VR": el.VR, "value": str(el.value)[:70]}
        for el in text_elements(source_files[0])
        if el.VR in ("PN", "LO", "SH", "LT", "DA", "AS") or el.tag.is_private
    ]
    return source_files, text_elements


@app.cell
def _(source_files, plt):
    _fig, _ax = plt.subplots(figsize=(5, 5))
    _ax.imshow(source_files[0].pixel_array, cmap="gray", vmin=-1000, vmax=400)
    _ax.set_title(f"BurnedInAnnotation = {source_files[0].get('BurnedInAnnotation')}")
    _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 6.2 - Clean three teaching files

    Complete `deidentify(ds, uid_map, pseudonym)` for the supplied files.

    1. Remove private tags and inspect the displayed standard fields to extend the removal list.
    2. Replace the patient name with ANON and use the given pseudonym as the ID.
    3. Reuse one old-to-new mapping for Study, Series, SOP Instance and Frame of Reference UIDs. Match File Meta's Media Storage SOP Instance UID to the new SOP Instance UID.
    4. Mask the example's top-left annotation region `[:120, :300]` with the minimum stored value. Check the image before and after and inspect pixels outside the region.
    5. Update the exercise's de-identification flags after the corresponding transformations.

    **Pair check.** Show that two source files sharing a series UID still share the replacement series UID. Explain why these fixture checks have limited coverage for external datasets and compare the scope with [DICOM PS3.15 Annex E](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/chapter_E.html).
    """)
    return


@app.cell
def _():
    import copy

    from pydicom.uid import generate_uid

    TAGS_TO_REMOVE = [
        "PatientBirthDate",
        "PatientAddress",
        "ReferringPhysicianName",
        # TODO: extend this list using the metadata you inspected.
    ]

    def deidentify(ds, uid_map, pseudonym="ANON-0001"):
        ds = copy.deepcopy(ds)
        # TODO 1: remove private tags.
        # TODO 2: remove the selected tags when present.
        # TODO 3: PatientName, PatientID
        # TODO 4: remap instance and grouping UIDs consistently.
        # TODO 5: redact the burned-in annotation in the teaching samples.
        # TODO 6: PatientIdentityRemoved
        return ds
    return deidentify, copy, generate_uid


@app.cell
def _(deidentify, source_files, mo):
    _uid_map = {}
    _processed = [deidentify(ds, _uid_map) for ds in source_files]
    deidentified_files = _processed if all(
        ds.get("PatientIdentityRemoved") == "YES" for ds in _processed
    ) else []
    mo.md("Inspect your edited headers and pixels before saving.")
    return (deidentified_files,)


@app.cell(hide_code=True)
def _(mo, deidentified_files):
    save_files = mo.ui.run_button(label="💾 Save the processed teaching files to outputs/anon/", disabled=not deidentified_files)
    save_files
    return (save_files,)


@app.cell
def _(OUTPUTS, mo, deidentified_files, save_files):
    mo.stop(not save_files.value, mo.md("*(click the button to save)*"))
    _out = OUTPUTS / "anon"
    _out.mkdir(parents=True, exist_ok=True)
    for _i, _d in enumerate(deidentified_files):
        _d.save_as(_out / f"anon_{_i:03d}.dcm", enforce_file_format=True)
    mo.md(f"Saved {len(deidentified_files)} files to `{_out}`")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** If a derived segmentation references a CT instance, what else would you inspect when that CT instance UID changes?
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. Would two patients with very different slice counts contribute equally to a file-level summary? When does that matter?
    2. How can a reconstruction kernel become a shortcut for a model?
    3. What evidence would you collect to verify that edited files still belong to the same series?
    """)
    return


if __name__ == "__main__":
    app.run()
