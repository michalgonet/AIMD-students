import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="01 · What is DICOM?",
    layout_file="layouts/01_dicom_introduction.slides.json",
)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 1 - What is DICOM?

    **AI in Medical Diagnosis** · About 15 minutes.

    Open a DICOM object, locate it in a study, and identify the metadata needed to interpret its pixels. Start by running the environment check. Blocks 2–5 cover file structure, pixel decoding, windowing and geometry. Blocks 6–8 cover metadata, segmentation and the capstone. Block 5b is independent study.
    """)
    return


@app.cell
def _(mo):
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / "data").resolve()
    return (DATA,)


@app.cell(hide_code=True)
def _(DATA, mo):
    import importlib
    import sys

    def _ver(name):
        try:
            m = importlib.import_module(name)
            return getattr(m, "__version__", "ok"), True
        except Exception as _e:  # noqa: BLE001
            return f"Missing ({type(_e).__name__})", False

    _rows = []
    _all_ok = True
    for _name, _why in [
        ("pydicom", "read and write DICOM"),
        ("numpy", "arrays"),
        ("matplotlib", "plots"),
        ("pandas", "metadata tables"),
        ("SimpleITK", "3D volumes and resampling"),
        ("pylibjpeg", "JPEG decoding / JPEG-LS / JPEG 2000"),
        ("libjpeg", "JPEG-LS plugin for pylibjpeg"),
        ("openjpeg", "JPEG 2000 plugin for pylibjpeg"),
        ("highdicom", "DICOM SEG"),
        ("nibabel", "NIfTI"),
    ]:
        _v, _ok = _ver(_name)
        _all_ok &= _ok
        _rows.append({"package": _name, "version": _v, "purpose": _why, "": "✅" if _ok else "❌"})

    _data_ok = (DATA / "chest_petct").exists()
    mo.vstack(
        [
            mo.md(f"**Python:** `{sys.version.split()[0]}` · **data directory:** `{DATA}`"),
            mo.ui.table(_rows, selection=None, show_column_summaries=False),
            mo.callout(
                mo.md("Environment ready."), kind="success"
            )
            if (_all_ok and _data_ok)
            else mo.callout(
                mo.md(
                    "Install the project dependencies with `uv sync --locked --python 3.12` "
                    "and check that `data/` is beside `notebooks/`."
                ),
                kind="danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.1 Objects, files and communication

    DICOM describes objects such as images, segmentations and reports, how to store them, and how to exchange them. Scanners can send instances to a PACS archive and workstations can retrieve them.

    A PNG export can keep the appearance of a slice while losing pixel spacing, patient orientation and the original intensity scale. Use the DICOM instance when your task involves measurement, volume reconstruction or quantitative analysis.

    > **Think it through.** What metadata would you need to measure a distance in millimetres from a CT screenshot?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid(
        """
        flowchart LR
            A[CT / MR / X-ray<br/>modality] -- C-STORE --> B[(PACS<br/>archive)]
            B -- C-FIND / C-MOVE<br/>or DICOMweb --> C[Radiology<br/>workstation]
            B -- export / DICOMweb --> D[AI pipeline<br/>pydicom, MONAI...]
            D -- DICOM SEG / SR --> B
            E[RIS / HIS<br/>orders] -. worklist .-> A
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.2 Patient, study, series and instance

    A patient can have many studies. One PET/CT study can contain a scout, a CT reconstruction and several PET reconstructions in distinct series. An instance is one DICOM object and may contain multiple frames.

    Use series UIDs to group files and instance UIDs to track individual objects. Descriptions are useful labels for people and can repeat. Keep the frame number as a separate index when an instance contains several frames.

    > **Make a prediction.** Two different slices from one CT reconstruction share which identifiers: study, series and/or instance? Check the diagram.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid(
        """
        flowchart TD
            P["👤 Patient<br/>PatientID"] --> S1["📋 Study<br/>StudyInstanceUID<br/>e.g. PET/CT on 14 Mar 2026"]
            P --> S2["📋 Study<br/>e.g. chest X-ray on 2 Jan 2026"]
            S1 --> R1["🎞 Series: CT<br/>SeriesInstanceUID"]
            S1 --> R2["🎞 Series: PET"]
            S1 --> R3["🎞 Series: SEG"]
            R1 --> I1["🖼 Instance<br/>SOPInstanceUID<br/>(one slice in this instance)"]
            R1 --> I2["🖼 Instance"]
            R1 --> I3["🖼 ... ×135"]
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.3 Open your first file

    Read the example with `pydicom.dcmread`. Find `Modality`, `Rows`, `Columns` and `SOPClassUID`. Predict the shape of one grayscale frame.

    Reading a dataset gives you access to its attributes. Accessing `pixel_array` asks pydicom to decode the image, which may require a compression plugin. A header can therefore be readable even when the pixels fail to decode.
    """)
    return


@app.cell
def _(DATA):
    import pydicom

    ds = pydicom.dcmread(DATA / "single" / "CT_small.dcm")
    ds
    return ds, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Keyword access gives you the value. Numeric tag lookup gives you a DataElement with a tag, VR and value. Which would you choose to build a browser that shows both the value and its type?
    """)
    return


@app.cell
def _(ds):
    {
        "Modality": ds.Modality,
        "SOPClassUID": f"{ds.SOPClassUID} ({ds.SOPClassUID.name})",
        "PatientID": ds.PatientID,
        "StudyInstanceUID": ds.StudyInstanceUID,
        "SeriesInstanceUID": ds.SeriesInstanceUID,
        "SOPInstanceUID": ds.SOPInstanceUID,
        "image dimensions": (ds.Rows, ds.Columns),
    }
    return


@app.cell
def _(ds):
    import matplotlib.pyplot as plt

    _fig, _ax = plt.subplots(figsize=(4, 4))
    _ax.imshow(ds.pixel_array, cmap="gray")
    _ax.set_title("CT_small.dcm — stored pixels")
    _ax.axis("off")
    _fig
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1.4 Compare modalities

    Compare a grayscale image, an RGB image and a multiframe object. Read the metadata before interpreting the array shape. A third axis can represent frames or colour samples.

    Interpret array dimensions together with `NumberOfFrames`, `SamplesPerPixel` and `PhotometricInterpretation`. For example, `(3, 512, 512)` could be three single-channel frames, whereas `(512, 512, 3)` is the usual decoded layout of one RGB frame.

    **In pairs.** Record a predicted shape, the observed shape and the metadata that explains it for two examples. Show which index selects one frame or one colour channel.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, pydicom):
    import numpy as np

    def preview(ds_):
        """Preview the file using the display transforms introduced in Blocks 3 and 4."""
        a = ds_.pixel_array
        if int(ds_.get("NumberOfFrames", 1)) > 1:
            a = a[a.shape[0] // 2]
        pi = ds_.PhotometricInterpretation
        if pi == "PALETTE COLOR" or pi.startswith("YBR") or a.ndim == 3:
            from pydicom.pixels import convert_color_space, apply_color_lut

            if pi == "PALETTE COLOR":
                a = apply_color_lut(a, ds_)
            elif pi.startswith("YBR"):
                a = convert_color_space(a, pi, "RGB")
            a = a.astype(float)
            return (a - a.min()) / (np.ptp(a) + 1e-9)
        a = a.astype(float)
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
        if pi == "MONOCHROME1":
            a = 1 - a
        return a

    gallery = []
    for _f in sorted((DATA / "single").glob("*.dcm")):
        _d = pydicom.dcmread(_f)
        gallery.append(
            {
                "File": _f.name,
                "Modality": _d.Modality,
                "Dimensions": f"{_d.Rows}×{_d.Columns}",
                "Frames": int(_d.get("NumberOfFrames", 1)),
                "Samples per pixel": _d.SamplesPerPixel,
                "Decoded shape": str(_d.pixel_array.shape),
                "Photometric": _d.PhotometricInterpretation,
                "Transfer Syntax": _d.file_meta.TransferSyntaxUID.name,
                "_img": preview(_d),
            }
        )
    return (gallery,)


@app.cell
def _(gallery, mo, plt):
    _fig, _axs = plt.subplots(2, 4, figsize=(14, 7))
    for _ax, _g in zip(_axs.ravel(), gallery):
        _ax.imshow(_g["_img"], cmap="gray")
        _ax.set_title(f'{_g["Modality"]} · {_g["File"]}', fontsize=9)
        _ax.axis("off")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.ui.table(
                [{k: v for k, v in g.items() if k != "_img"} for g in gallery],
                selection=None,
                show_column_summaries=False,
            ),
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** A plausible-looking array can still have incorrect units, reversed display polarity or distorted geometry. Pick one failure and name a check that could expose it.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. Which metadata would you need to measure a distance on an exported screenshot?
    2. Which identifiers change when two images belong to distinct reconstructions of the same study?
    3. How would you distinguish three grayscale frames from a single colour image?
    """)
    return


if __name__ == "__main__":
    app.run()
