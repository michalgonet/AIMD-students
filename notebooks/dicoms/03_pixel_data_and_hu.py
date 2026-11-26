import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="03 · Pixel data and HU")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    return DATA, mo, np, plt, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 3 - Pixel data and Hounsfield units

    ## 3.1 Describe the array

    Before decoding, inspect rows, columns, samples per pixel, bits allocated, bits stored and pixel representation. Bits allocated describe the container. Bits stored describe the meaningful bits. Pixel representation distinguishes signed and unsigned values.

    Signed samples allow negative stored values. The decoded NumPy dtype may be `int16` even if the file uses only 12 meaningful bits. Check both the dtype and the bit-depth attributes when comparing files.

    > **Predict.** What values can a signed 12-bit sample represent if it occupies a 16-bit container?
    """)
    return


@app.cell
def _(DATA, pydicom):
    def load_ct_series(folder, reference="ct-*.dcm"):
        """Read and sort slices by patient z position in this axial example."""
        dss = [pydicom.dcmread(f) for f in folder.glob(reference)]
        return sorted(dss, key=lambda d: float(d.ImagePositionPatient[2]))

    chest_slices = load_ct_series(DATA / "chest_petct")
    ds_ct = chest_slices[75]

    _attributes = [
        ("Rows", "row count (height)"),
        ("Columns", "column count (width)"),
        ("SamplesPerPixel", "1 = grayscale, 3 = colour"),
        ("PhotometricInterpretation", "how to interpret samples"),
        ("BitsAllocated", "container bits per sample"),
        ("BitsStored", "meaningful bits per sample"),
        ("HighBit", "highest meaningful bit (usually BitsStored-1)"),
        ("PixelRepresentation", "0 = unsigned, 1 = signed (U2)"),
        ("RescaleSlope", "slope for conversion to physical units"),
        ("RescaleIntercept", "intercept"),
        ("RescaleType", "unit after conversion"),
        ("PixelPaddingValue", "value outside the field of view"),
    ]
    [{"Attribute": a, "value": str(ds_ct.get(a, "—")), "Meaning": z} for a, z in _attributes]
    return ds_ct, chest_slices


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.2 Decode stored pixels

    `PixelData` holds bytes. `pixel_array` decodes them using the transfer syntax and image attributes. Compare the compressed and uncompressed examples. Record the byte counts, shapes and data types.

    Lossless compression is expected to preserve sample values for the same source image. Compare complete decoded arrays with `np.array_equal` when you know the pair shares a source. Equal shapes or similar histograms give weaker evidence.

    > **Think it through.** What check would show whether two files decoded to exactly the same values?
    """)
    return


@app.cell
def _(DATA, ds_ct, np, pydicom):
    from pydicom.pixels import get_decoder

    _a = pydicom.dcmread(DATA / "single" / "ct_512_uncompressed.dcm")
    _b = pydicom.dcmread(DATA / "single" / "CT_512_jpeg2000.dcm")

    def _info(display_name, d):
        expected = d.Rows * d.Columns * d.BitsAllocated // 8 * d.SamplesPerPixel
        return {
            "file": display_name,
            "Transfer Syntax": d.file_meta.TransferSyntaxUID.name,
            "len(PixelData) [B]": len(d.PixelData),
            "uncompressed [B]": expected,
            "compression ratio": round(expected / len(d.PixelData), 2),
            "decoder available?": get_decoder(d.file_meta.TransferSyntaxUID).is_available
            if d.file_meta.TransferSyntaxUID.is_compressed
            else "not required",
        }

    {
        "comparison": [_info("uncompressed", _a), _info("lossless JPEG 2000", _b), _info("chest CT (JPEG-LS)", ds_ct)],
        "identical decoded samples?": bool(np.array_equal(_a.pixel_array, _b.pixel_array)),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    If a decoder is unavailable, inspect the transfer syntax and the installed decoding plugins. A decoding error alone gives insufficient evidence to conclude the file is corrupt.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.3 Convert stored values to HU

    For these CT examples, use `HU = stored * RescaleSlope + RescaleIntercept`. Apply it in floating point and read the parameters for each slice.

    HU are calibrated relative to water, with water near 0 HU and air near −1000 HU. Preserve a floating-point HU array for measurements. Display transforms come later and can clip values that you would still want for analysis.

    **Worked example.** If the stored value is 512, the slope 2 and the intercept -1024, the result is 0 HU. Predict the result for 500 before checking it by hand. Which shortcut would fail here?
    """)
    return


@app.cell
def _(DATA, ds_ct, plt, pydicom):
    _d = pydicom.dcmread(DATA / "single" / "ct_512_uncompressed.dcm")
    stored_values = _d.pixel_array
    _hu512 = stored_values * float(_d.RescaleSlope) + float(_d.RescaleIntercept)

    _fig, _axs = plt.subplots(1, 2, figsize=(12, 3.2))
    _axs[0].hist(stored_values.ravel(), bins=200, color="tab:gray")
    _axs[0].set_title(f"Stored values ({stored_values.dtype}), min={stored_values.min()}, max={stored_values.max()}")
    _axs[1].hist(_hu512.ravel(), bins=200, color="tab:blue")
    _axs[1].set_title(f"HU = stored × {float(_d.RescaleSlope):g} + ({float(_d.RescaleIntercept):g})")
    for _x, _n in [(-1000, "air"), (0, "water"), (-100, "fat")]:
        _axs[1].axvline(_x, ls="--", c="k", lw=0.8)
        _axs[1].text(_x, _axs[1].get_ylim()[1] * 0.8, _n, rotation=90, ha="right", fontsize=8)
    for _a in _axs:
        _a.set_yscale("log")
    _fig.suptitle("file ct_512_uncompressed.dcm", fontsize=10)
    _fig.tight_layout()

    # For this chest CT series, slope 1 and intercept 0 leave the HU values unchanged.
    hu = ds_ct.pixel_array * float(ds_ct.RescaleSlope) + float(ds_ct.RescaleIntercept)
    {
        "CT_512: (slope, intercept)": (float(_d.RescaleSlope), float(_d.RescaleIntercept)),
        "Chest CT: (slope, intercept)": (float(ds_ct.RescaleSlope), float(ds_ct.RescaleIntercept)),
        "plot": _fig,
    }
    return (hu,)


@app.cell(hide_code=True)
def _(mo, np):
    _stored = np.array([0, 500, 512, 550], dtype=np.int16)
    _slope, _intercept = 2.0, -1024.0
    _hu = _stored.astype(np.float32) * _slope + _intercept
    mo.accordion({
        "Reveal the conversion for four stored samples": mo.ui.table(
            [{"Stored value": int(a), "HU": float(b)} for a, b in zip(_stored, _hu)],
            selection=None,
            show_column_summaries=False,
        )
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Identify padding

    Pixels outside the reconstructed field can distort histograms and summary statistics. Compare the declared `PixelPaddingValue` with the image values and the location of border pixels.

    `PixelPaddingValue` describes a stored sample value. If you are already working in HU, apply the same scaling to the padding value before comparing. Inspect the border and exclude padding from statistics when the evidence supports that rule.
    """)
    return


@app.cell
def _(ds_ct, hu, np, plt):
    _by_tag = ds_ct.pixel_array == int(ds_ct.PixelPaddingValue)
    padding_mask = hu < -1024  # Sample-specific padding rule for this demonstration.

    _fig, _axs = plt.subplots(1, 2, figsize=(9, 4.5))
    _axs[0].imshow(hu, cmap="gray", vmin=-1100, vmax=400)
    _axs[0].set_title("HU")
    _axs[1].imshow(padding_mask, cmap="Reds")
    _axs[1].set_title(f"HU < -1024: {padding_mask.mean():.1%} of pixels")
    for _a in _axs:
        _a.axis("off")
    {
        "header PixelPaddingValue": int(ds_ct.PixelPaddingValue),
        "pixels with this value": f"{_by_tag.mean():.1%}",
        "observed value outside the FOV": float(hu.min()),
        "mean HU including padding": round(float(hu.mean()), 1),
        "mean HU excluding padding": round(float(hu[~padding_mask].mean()), 1),
        "plot": _fig,
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    This sample declares padding of -2000, while the border includes -3024. Compare the histograms with and without those border pixels. Document the sample-specific rule used to exclude them.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.4 Probe HU with a region of interest

    The controls specify x (column) and y (row), while NumPy takes `[y, x]`. Use the 5 × 5 region to compare nearby values. Place it inside a fairly uniform area, then move it to a boundary.

    A single voxel can mix several tissues when it crosses a boundary. Comparing the mean and spread of an interior region and a boundary region helps you see this partial-volume effect.

    > **Predict.** How will moving onto the boundary affect the mean and spread?
    """)
    return


@app.cell(hide_code=True)
def _(mo, chest_slices):
    slice_number = mo.ui.slider(0, len(chest_slices) - 1, value=75, label="Slice", show_value=True)
    probe_x = mo.ui.slider(0, 511, value=256, label="x (column)", show_value=True)
    probe_y = mo.ui.slider(0, 511, value=200, label="y (row)", show_value=True)
    mo.hstack([slice_number, probe_x, probe_y])
    return probe_x, probe_y, slice_number


@app.cell
def _(mo, np, plt, chest_slices, probe_x, probe_y, slice_number):
    _d = chest_slices[slice_number.value]
    _hu = _d.pixel_array * float(_d.RescaleSlope) + float(_d.RescaleIntercept)
    _x, _y = probe_x.value, probe_y.value
    _roi = _hu[max(_y - 2, 0) : _y + 3, max(_x - 2, 0) : _x + 3]

    _fig, _ax = plt.subplots(figsize=(6, 6))
    _ax.imshow(_hu, cmap="gray", vmin=-1000, vmax=400)
    _ax.axhline(_y, c="yellow", lw=0.5)
    _ax.axvline(_x, c="yellow", lw=0.5)
    _ax.add_patch(plt.Rectangle((_x - 2.5, _y - 2.5), 5, 5, fill=False, ec="red", lw=1.5))
    _ax.set_title(f"Slice {slice_number.value}, z = {float(_d.ImagePositionPatient[2]):.1f} mm")
    _ax.axis("off")
    mo.hstack(
        [
            _fig,
            mo.md(
                f"""
    ### ROI 5×5 @ ({_x}, {_y})
    - piksel: **{_hu[_y, _x]:.0f} HU**
    - mean: **{_roi.mean():.1f} HU**
    - standard deviation: {_roi.std():.1f} HU
    - min / max: {_roi.min():.0f} / {_roi.max():.0f}
    """
            ),
        ],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 3.1 - Measure four regions

    Use the probe to estimate HU for air, fat, aorta and bone. Enter your values in `measurements` and record slice, x and y so a partner can reproduce each measurement. Compare two placements in one tissue and explain any change.
    """)
    return


@app.cell
def _():
    measurements = {
        "air": None,  # TODO enter your measured HU
        "fat": None,  # TODO
        "aorta": None,  # TODO
        "bone": None,  # TODO
    }
    return (measurements,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 3.2 - Implement HU conversion

    Complete `to_hu(ds)` using both rescale parameters and the defaults of 1 and 0. Return a floating-point array. Check your function with the supplied examples, then explain the result for stored values 0 and 512 at slope 2 and intercept -1024. A file whose units already match HU leaves this conversion unchanged.
    """)
    return


@app.cell
def _(np):
    def to_hu(ds):
        arr = ds.pixel_array
        # TODO
        return arr.astype(np.float32)
    return (to_hu,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.5 Display polarity

    For monochrome images, `MONOCHROME1` maps low display values to white and `MONOCHROME2` maps them to black. Keep the display transform separate from stored intensities used for measurement.

    Polarity controls the grayscale presentation. Keep the image sent to the viewer separate from the array used for HU measurements, so changing the display cannot change a measurement.

    > **Think it through.** Which parts of a display histogram change after inverting the normalized values?
    """)
    return


@app.cell
def _(DATA, plt, pydicom):
    ds_cr = pydicom.dcmread(DATA / "single" / "CR_monochrome1.dcm")
    _a = ds_cr.pixel_array

    _fig, _axs = plt.subplots(1, 2, figsize=(9, 5))
    _axs[0].imshow(_a, cmap="gray")
    _axs[0].set_title("Default display with imshow(pixel_array)")
    _axs[1].imshow(_a.max() - _a, cmap="gray")
    _axs[1].set_title("display polarity inverted (MONOCHROME1)")
    for _x in _axs:
        _x.axis("off")
    _fig.suptitle(f"{ds_cr.Modality} · {ds_cr.PhotometricInterpretation} · {ds_cr.get('BodyPartExamined')}")
    _fig
    return (ds_cr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 3.3 - Normalize for display

    Complete `normalize_for_display(ds)`. Stretch the 0.5th and 99.5th percentiles to [0, 1], clip the tails and invert the normalized array for `MONOCHROME1`. Compare the displayed result for each polarity. As an extension, decide what your function should return when the two percentiles coincide.
    """)
    return


@app.cell
def _(np):
    def normalize_for_display(ds):
        a = ds.pixel_array.astype(np.float32)
        # TODO scale by percentiles and invert for MONOCHROME1
        return a
    return (normalize_for_display,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Colour and multiple frames

    Inspect the shape and metadata of the ultrasound and multiframe examples. Select a frame only after identifying which axis represents time or frame number. In an RGB array, the last axis represents colour channels.

    > **Think it through.** How would you distinguish a three-frame grayscale image from one RGB frame?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    frame = mo.ui.slider(0, 9, value=5, label="MR frame", show_value=True)
    frame
    return (frame,)


@app.cell
def _(DATA, frame, plt, pydicom):
    _us = pydicom.dcmread(DATA / "single" / "US_rgb.dcm")
    _mf = pydicom.dcmread(DATA / "single" / "MR_multiframe.dcm")
    _mr = pydicom.dcmread(DATA / "single" / "mr_with_overlay.dcm")
    _ov = _mr.overlay_array(0x6000)

    _fig, _axs = plt.subplots(1, 3, figsize=(14, 4.5))
    _axs[0].imshow(_us.pixel_array)
    _axs[0].set_title(f"US RGB {_us.pixel_array.shape}")
    _axs[1].imshow(_mf.pixel_array[frame.value], cmap="gray")
    _axs[1].set_title(f"MR multi-frame {_mf.pixel_array.shape}\nFrame {frame.value}")
    _axs[2].imshow(_mr.pixel_array, cmap="gray")
    _axs[2].imshow(_ov, cmap="autumn", alpha=_ov * 0.9)
    _axs[2].set_title("MR + Overlay (6000,3000)\n(graphic stored in the dataset)")
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    Routine MR image intensities depend on the acquisition and reconstruction. A value of 500 can have different meanings in different series. Compare the two distributions before choosing a normalization method.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** Which steps affect physical units, and which only affect the displayed grayscale value? Explain where you would place CT windowing in the pipeline.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. Which attributes and array properties would you check if values expected to be negative decode as large positives?
    2. How would you tell whether an extreme value is padding or part of the reconstructed image?
    3. What changes in the ROI when you move it across a tissue boundary?
    """)
    return


if __name__ == "__main__":
    app.run()
