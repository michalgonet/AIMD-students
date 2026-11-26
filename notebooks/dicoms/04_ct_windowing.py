import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="04 · CT windowing")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    return DATA, mo, np, plt, pydicom


@app.cell
def _(DATA, mo, np, pydicom):
    @mo.cache
    def load_hu_volume(folder: str, reference: str = "ct-*.dcm"):
        from pathlib import Path

        dss = sorted(
            (pydicom.dcmread(f) for f in Path(folder).glob(reference)),
            key=lambda d: float(d.ImagePositionPatient[2]),
        )
        vol = np.stack([d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in dss])
        return vol, dss

    with mo.status.spinner("Loading the 135 CT slices…"):
        vol_hu, ct_slices = load_hu_volume(str(DATA / "chest_petct"))
    return ct_slices, vol_hu


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 4 - CT windowing

    ## 4.1 Why select an intensity range?

    Compare the same slice displayed across its full range and with a soft-tissue window. Mapping approximately 4,000 HU to 256 display levels gives about 16 HU per level, so 20–80 HU occupies only a few levels.

    Windowing is a display mapping from HU to brightness. Keep the HU array available when you need to change the window later or measure tissue intensities.

    > **Predict.** What detail should become easier to distinguish when the displayed range narrows? What detail could disappear?
    """)
    return


@app.cell
def _(plt, vol_hu):
    _s = vol_hu[75]
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 5.5))
    _axs[0].imshow(_s, cmap="gray", vmin=_s.min(), vmax=_s.max())
    _axs[0].set_title(f"full range [{_s.min():.0f}, {_s.max():.0f}] HU")
    _axs[1].imshow(_s, cmap="gray", vmin=-160, vmax=240)
    _axs[1].set_title("mediastinal window: C=40, W=400")
    for _a in _axs:
        _a.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.2 Window centre and width

    For the simplified mapping used here, the bounds are C − W/2 and C + W/2. Subtract the lower bound from HU, divide by W, then clip to [0, 1]. The DICOM LINEAR rule uses a half-unit offset and a width of W − 1 in its linear segment.

    Increasing width includes a larger HU interval and reduces the brightness change per HU. Moving the centre shifts the interval. When matching a viewer numerically, check which mapping it uses, especially for narrow windows and boundary values.

    | Preset | Centre (HU) | Width (HU) |
    |---|---:|---:|
    | Lung | -600 | 1500 |
    | Mediastinum | 40 | 400 |
    | Bone | 400 | 1800 |
    | Brain | 40 | 80 |
    | Liver | 60 | 160 |

    **Worked example.** At C = 40 and W = 400, the bounds are -160 and 240 HU. A 40 HU voxel maps to 0.5 and a 300 HU voxel maps to 1.

    > **Predict, then test.** Hold C fixed and halve W. What happens to a voxel at C? What happens to the slope between the bounds?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    PRESETS = {
        "lung (-600 / 1500)": (-600, 1500),
        "mediastinal (40 / 400)": (40, 400),
        "bone (400 / 1800)": (400, 1800),
        "brain (40 / 80)": (40, 80),
        "liver (60 / 160)": (60, 160),
        "from the DICOM header": None,
    }
    preset = mo.ui.dropdown(PRESETS, value="mediastinal (40 / 400)", label="preset")
    preset
    return (preset,)


@app.cell(hide_code=True)
def _(mo, preset, ct_slices):
    # Recreate sliders at the selected preset values.
    if preset.value is None:
        _c0, _w0 = float(ct_slices[0].WindowCenter), float(ct_slices[0].WindowWidth)
    else:
        _c0, _w0 = preset.value
    window_center = mo.ui.slider(-1200, 1500, step=10, value=_c0, label="Center (C)", show_value=True)
    window_width = mo.ui.slider(10, 4000, step=10, value=_w0, label="Width (W)", show_value=True)
    slice_index = mo.ui.slider(0, len(ct_slices) - 1, value=75, label="Slice", show_value=True)
    mo.hstack([window_center, window_width, slice_index])
    return slice_index, window_center, window_width


@app.cell
def _(np):
    def apply_window(hu, c, w):
        lo, hi = c - w / 2, c + w / 2
        return np.clip((hu - lo) / (hi - lo), 0.0, 1.0)
    return (apply_window,)


@app.cell
def _(np, slice_index, window_center, window_width, plt, vol_hu, apply_window):
    _hu = vol_hu[slice_index.value]
    _c, _w = window_center.value, window_width.value
    _lo, _hi = _c - _w / 2, _c + _w / 2

    _fig = plt.figure(figsize=(13, 6))
    _gs = _fig.add_gridspec(2, 2, width_ratios=[1.3, 1])
    _ax_img = _fig.add_subplot(_gs[:, 0])
    _ax_h = _fig.add_subplot(_gs[0, 1])
    _ax_f = _fig.add_subplot(_gs[1, 1], sharex=_ax_h)

    _ax_img.imshow(apply_window(_hu, _c, _w), cmap="gray", vmin=0, vmax=1)
    _ax_img.set_title(f"C={_c:.0f}  W={_w:.0f}  →  [{_lo:.0f}, {_hi:.0f}] HU")
    _ax_img.axis("off")

    _ax_h.hist(_hu[_hu > -2000].ravel(), bins=300, range=(-1100, 1600), color="tab:gray")
    _ax_h.axvspan(_lo, _hi, color="gold", alpha=0.3)
    _ax_h.set_yscale("log")
    _ax_h.set_title("HU histogram (yellow indicates the window)")

    _x = np.linspace(-1100, 1600, 600)
    _ax_f.plot(_x, apply_window(_x, _c, _w), c="k")
    _ax_f.set_ylabel("brightness")
    _ax_f.set_xlabel("HU")
    _ax_f.set_title("transfer function (VOI LUT)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    example_hu = mo.ui.slider(-1400, 1400, step=10, value=40, label="Example voxel (HU)")
    mo.vstack([
        mo.md("**Predict, then test.** At -800 HU, which windows still show a change if you increase HU?"),
        example_hu,
    ])
    return (example_hu,)


@app.cell(hide_code=True)
def _(example_hu, mo, np, apply_window):
    _rows = []
    for _label, _center, _width in (("Lung", -600, 1500), ("Mediastinum", 40, 400), ("Bone", 400, 1800)):
        _display = float(apply_window(np.asarray(example_hu.value), _center, _width))
        _state = "black" if _display == 0 else "white" if _display == 1 else "between bounds"
        _rows.append({"Window": _label, "Display value": round(_display, 3), "Result": _state})
    mo.ui.table(_rows, selection=None, show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.3 Use the window stored in the file

    Explore the stored window and compare it with a custom setting. `apply_voi_lut` uses the VOI information in the dataset. Prepare the modality values first so the input has the units expected by the window.

    When a file has several paired window centres and widths, keep each pair together. A window chosen for one tissue can hide contrast in another, even though both views use the same HU data.

    > **Think it through.** Why might a single file contain several centres and widths?
    """)
    return


@app.cell
def _(np, ct_slices, apply_window):
    from pydicom.pixels import apply_voi_lut, apply_modality_lut

    _d = ct_slices[75]
    _hu = apply_modality_lut(_d.pixel_array, _d)
    _voi = apply_voi_lut(_hu, _d)  # Use the header window centre and width.
    _voi01 = (_voi - _voi.min()) / (_voi.max() - _voi.min())
    _custom = apply_window(_hu, float(_d.WindowCenter), float(_d.WindowWidth))
    {
        "header WindowCenter": _d.WindowCenter,
        "header WindowWidth": _d.WindowWidth,
        "maximum absolute difference from apply_voi_lut": float(np.abs(_custom - _voi01).max()),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    The grayscale pipeline runs from stored values through modality transformation, VOI transformation and presentation. Trace one voxel through the first two transformations and explain the unit at each stage.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4.1 - Measure clipping

    For slice 75, keep pixels above -2000 HU using this example's padding rule. Compute the fraction mapped to exactly 0 or 1 for both lung and mediastinal windows. Store fractions in [0, 1]. Split the counts into the dark and bright ends, then compare which structures contribute to each end.
    """)
    return


@app.cell
def _(vol_hu, apply_window):
    _hu = vol_hu[75]
    lung_clipping = None  # TODO
    mediastinal_clipping = None  # TODO
    return lung_clipping, mediastinal_clipping


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.4 Windowed channels for AI

    A model can receive several views of the same HU array as separate channels. Each view highlights a range and clips values beyond its bounds.

    Channel order and window parameters are part of model preprocessing. Record them with the model and reuse them at inference. A model trained with lung, mediastinum and bone in that order receives different inputs if you swap two channels.

    ### Exercise 4.2 - Build a three-channel image

    Implement `to_three_channels(hu)`. Stack lung, mediastinal and bone windows as R, G and B in a `float32` array of shape (H, W, 3). Compare all three channel values for an input of -800 HU and 800 HU using a tiny synthetic array. Explain why a coloured pixel is a combination of window responses.
    """)
    return


@app.cell
def _(np, apply_window):
    def to_three_channels(hu):
        # TODO
        return None
    return (to_three_channels,)


@app.cell
def _(to_three_channels, mo, slice_index, plt, vol_hu):
    _rgb = to_three_channels(vol_hu[slice_index.value])
    mo.stop(_rgb is None, mo.md("Complete Exercise 4.2 to preview your image."))
    _fig, _ax = plt.subplots(figsize=(5, 5))
    _ax.imshow(_rgb)
    _ax.set_title("Your windowed channels")
    _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** Two slices have identical window settings but different shapes on screen. Which geometry attributes do you need to tell whether this difference is physical?
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. With the centre fixed, how does changing width affect voxels near and far from the centre?
    2. How would you tell whether saturation comes mostly from the lower or upper window bound?
    3. What preprocessing details would a colleague need to reproduce your three-channel input?
    """)
    return


if __name__ == "__main__":
    app.run()
