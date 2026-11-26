import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="05b · Advanced geometry")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    return DATA, mo, np, pd, plt, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 5b - Advanced DICOM geometry

    Use this block to diagnose cases where a stack looks correct but its patient coordinates are wrong. Keep an example from Block 5 open for comparison. Some demonstrations use code you write in this block and will appear after you complete the indicated exercise.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    # ---------- helpers used by the demonstrations ----------
    def sort_headers(dss):
        _iop = np.array(dss[0].ImageOrientationPatient, float)
        _n = np.cross(_iop[:3], _iop[3:])
        return sorted(dss, key=lambda d: float(np.dot(_n, np.array(d.ImagePositionPatient, float))))

    def patient_coordinates(ds, i, j):
        _iop = np.array(ds.ImageOrientationPatient, float)
        _dy, _dx = (float(v) for v in ds.PixelSpacing)
        return np.array(ds.ImagePositionPatient, float) + i * _dx * _iop[:3] + j * _dy * _iop[3:]

    def hu(ds):
        return ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))

    def norm_pct(a, lo=1, hi=99, invert=False, exclude_zeros=False):
        a = a.astype(np.float32)
        _l, _h = np.percentile(a[a > 0] if exclude_zeros else a, [lo, hi])
        a = np.clip((a - _l) / (_h - _l + 1e-9), 0, 1)
        return 1 - a if invert else a

    _OPPOSITE = {"L": "R", "R": "L", "A": "P", "P": "A", "H": "F", "F": "H"}

    def opposite_label(orientation_label):
        return "".join(_OPPOSITE[ch] for ch in orientation_label)

    def draw_orientation_labels(ax, right_label, bottom_label):
        """Draw orientation labels at the screen edges."""
        _t = dict(transform=ax.transAxes, color="orange", fontsize=12, fontweight="bold", ha="center", va="center")
        ax.text(0.97, 0.5, right_label, **_t)
        ax.text(0.03, 0.5, opposite_label(right_label), **_t)
        ax.text(0.5, 0.04, bottom_label, **_t)
        ax.text(0.5, 0.96, opposite_label(bottom_label), **_t)
        ax.set_xticks([])
        ax.set_yticks([])

    return (
        hu,
        norm_pct,
        draw_orientation_labels,
        sort_headers,
        patient_coordinates,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.1 Identify the source of geometry

    Compare the values in the table. Geometry follows `ImageOrientationPatient` (IOP), `ImagePositionPatient` (IPP) and `PixelSpacing`, interpreted within a frame of reference. `PatientPosition` describes how the patient was placed relative to the equipment.

    Read the orientation and position together. A correct-looking viewer label tells you little about where the origin lies or how far apart the samples are.

    > **Think it through.** Which fields would you need to locate the centre of pixel [0, 0] in a different series?
    """)
    return


@app.cell
def _(DATA, mo, pd, pydicom):
    @mo.cache
    def series_summary(root: str):
        from pathlib import Path as _P

        _kw = [
            "Modality", "SeriesDescription", "PatientPosition", "PatientOrientation", "ImageOrientationPatient",
            "PixelSpacing", "SliceThickness", "SliceLocation", "GantryDetectorTilt", "ReconstructionDiameter",
            "PositionReferenceIndicator", "ViewPosition", "Laterality",
        ]
        _series = {}
        for _f in sorted(_P(root).rglob("*")):
            if not _f.is_file():
                continue
            try:
                _d = pydicom.dcmread(_f, stop_before_pixels=True)
            except Exception:  # noqa: BLE001
                continue
            _uid = _d.get("SeriesInstanceUID")
            if _uid in _series:
                _series[_uid]["files"] += 1
                continue
            _w = {"folder": _f.parent.relative_to(root).as_posix(), "files": 1}
            for _k in _kw:
                _v = _d.get(_k)
                _w[_k] = "—" if _v is None else (", ".join(str(round(float(x), 3)) for x in _v) if _k in ("ImageOrientationPatient", "PixelSpacing") else str(_v))
            _w["Functional Groups"] = "yes" if "PerFrameFunctionalGroupsSequence" in _d else ""
            _series[_uid] = _w
        return pd.DataFrame(list(_series.values()))

    with mo.status.spinner("Reading headers…"):
        overview = series_summary(str(DATA))
    overview
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare HFS chest acquisitions with the FFS whole-body example. Record which directions stay the same in patient coordinates and which descriptive fields change.
    """)
    return


@app.cell
def _(DATA, pydicom, sort_headers):
    # Read series headers without decoding pixel data.
    def _headers(folder, predicate):
        _w = []
        for _f in sorted(folder.iterdir()):
            try:
                _d = pydicom.dcmread(_f, stop_before_pixels=True)
            except Exception:  # noqa: BLE001
                continue
            if predicate(_d):
                _w.append(_d)
        return _w

    _frame = DATA / "chest_petct"
    ct_hdr = sort_headers(_headers(_frame, lambda d: d.get("SeriesDescription") == "CT IMAGES"))
    pet_hdr = sort_headers(_headers(_frame, lambda d: d.get("SeriesDescription") == "PET AC"))
    scout = pydicom.dcmread(_headers(_frame, lambda d: "LOCALIZER" in d.get("ImageType", []))[0].filename)
    head_headers = sort_headers(_headers(DATA / "head_ct_tilt", lambda d: d.Modality == "CT"))
    phantom_headers = sort_headers(_headers(DATA / "phantom_kernels" / "smooth_kernel_UB", lambda d: d.Modality == "CT"))

    _juno = DATA / "final_task" / "mystery"
    juno_hdr = sort_headers(_headers(_juno, lambda d: d.Modality == "CT" and "AXIAL" in d.ImageType))
    juno_topo = [pydicom.dcmread(d.filename) for d in _headers(_juno, lambda d: "LOCALIZER" in d.get("ImageType", []))]
    juno_topo.sort(key=lambda d: abs(float(d.ImageOrientationPatient[0])))  # Lateral scout first, then AP scout.
    {
        "Chest CT": len(ct_hdr),
        "PET AC": len(pet_hdr),
        "Head CT (gantry tilt)": len(head_headers),
        "Phantom": len(phantom_headers),
        "Whole-body CT": len(juno_hdr),
        "scouts": [f"{d.SeriesDescription} IOP={[round(float(x), 3) for x in d.ImageOrientationPatient]}" for d in [scout, *juno_topo]],
    }
    return ct_hdr, phantom_headers, head_headers, juno_hdr, juno_topo, pet_hdr, scout


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.2 Derive the orientation letters

    For each screen edge, find the corresponding direction in patient space. Its signed components determine the patient-relative letters, ordered by magnitude. `PatientOrientation`, when present, describes the in-plane patient directions.

    Opposite edges have opposite directions. Compute the direction of increasing column index for the right edge, then negate it for the left edge. Use the same reasoning for row indices at the bottom and top.

    > **Predict.** What would a large positive posterior component and a smaller negative superior component produce?
    """)
    return


@app.cell
def _(
    mo,
    DATA,
    ct_hdr,
    direction_label,
    head_headers,
    hu,
    juno_topo,
    norm_pct,
    np,
    plt,
    pydicom,
    draw_orientation_labels,
    scout,
):
    mo.stop(direction_label([1, 0, 0]) is None, mo.md("Complete Exercise 5b.1 to run this demonstration."))
    def _panel(ax, img, ds, title):
        _iop = np.array(ds.ImageOrientationPatient, float)
        _dy, _dx = (float(v) for v in ds.PixelSpacing)
        ax.imshow(img, cmap="gray", aspect=_dy / _dx)
        draw_orientation_labels(ax, direction_label(_iop[:3]), direction_label(_iop[3:]))
        ax.set_title(f"{title}\nr→{direction_label(_iop[:3])}, c↓{direction_label(_iop[3:])}", fontsize=9)

    _fig, _axs = plt.subplots(2, 3, figsize=(15, 10))
    _ct = pydicom.dcmread(ct_hdr[75].filename)
    _panel(_axs[0, 0], np.clip(hu(_ct), -160, 240), _ct, "Chest CT (axial, HFS)")
    _g = pydicom.dcmread(head_headers[14].filename)
    _panel(_axs[0, 1], np.clip(hu(_g), -20, 120), _g, f"Head CT, tilt {_g.GantryDetectorTilt}°")
    _panel(_axs[0, 2], norm_pct(scout.pixel_array), scout, "Chest scout (AP)")
    _panel(_axs[1, 0], norm_pct(juno_topo[1].pixel_array, exclude_zeros=True), juno_topo[1], "AP scout (FFS)")
    _panel(_axs[1, 1], norm_pct(juno_topo[0].pixel_array, exclude_zeros=True), juno_topo[0], "Lateral scout (FFS)")

    _cr = pydicom.dcmread(DATA / "single" / "CR_monochrome1.dcm")
    _po = list(_cr.PatientOrientation)
    _axs[1, 2].imshow(norm_pct(_cr.pixel_array, invert=True), cmap="gray")
    draw_orientation_labels(_axs[1, 2], _po[0], _po[1])
    _axs[1, 2].set_title(f"CR: IOP absent → PatientOrientation = {_po}\nViewPosition={_cr.ViewPosition}, Laterality={_cr.Laterality}", fontsize=9)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    On the head CT, the lower edge is labelled PF because the direction has posterior and inferior components. Compare it with the corresponding direction on the chest CT.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5b.1 - Label a direction

    Complete `direction_label(v, threshold)`. Include components whose absolute values exceed the threshold, order them by descending magnitude and choose letters from their signs. Try equal magnitudes and a value exactly at the threshold. Explain what order your code uses for ties.
    """)
    return


@app.cell
def _(np):
    def direction_label(v, threshold=0.1):
        # TODO: label the signed components in decreasing magnitude.
        return None
    return (direction_label,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.3 Compare patient position and slice location

    HFS and FFS describe patient placement. `SliceLocation` is relative to an implementation-specific reference. Test it against projected IPP values before assuming the sequences agree.

    A sign convention can appear consistent on a single scanner example and reverse in another one. Compare several actual slice positions before trusting a fallback field.

    > **Predict.** If a field changes sign between two examples, what happens when you sort it in ascending order?
    """)
    return


@app.cell
def _(ct_hdr, head_headers, juno_hdr, np, plt):
    def _s(d):
        _iop = np.array(d.ImageOrientationPatient, float)
        return float(np.dot(np.cross(_iop[:3], _iop[3:]), np.array(d.ImagePositionPatient, float)))

    _fig, _axs = plt.subplots(1, 3, figsize=(15, 4))
    for _ax, (_series_name, _hdr) in zip(
        _axs, [("Chest CT (GE, HFS)", ct_hdr), ("Whole-body CT (Siemens, FFS)", juno_hdr), ("Head CT (GE, tilt 18.5°)", head_headers)]
    ):
        _x = [_s(d) for d in _hdr]
        _y = [float(d.SliceLocation) for d in _hdr]
        _ax.plot(_x, _y, ".")
        _lim = [min(_x + _y), max(_x + _y)]
        _ax.plot(_lim, _lim, "k--", lw=0.8, label="y = x")
        _ax.set_xlabel("n · IPP [mm]")
        _ax.set_ylabel("SliceLocation [mm]")
        _ax.set_title(f"{_series_name}\nPatientPosition = {_hdr[0].PatientPosition}", fontsize=10)
        _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    For the chest example, `SliceLocation` follows z. In the whole-body example it follows −z. Use projected slice positions to justify the ordering you choose.
    """),
        kind="danger",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reorient a prone acquisition

    Follow the example and track the patient directions after each array flip or transpose. For these axis-aligned data, permutations and flips preserve sample values. An oblique acquisition needs geometric resampling to change the sampling directions.
    """)
    return


@app.cell
def _(mo, ct_hdr, direction_label, hu, np, plt, pydicom, draw_orientation_labels, patient_coordinates):
    mo.stop(direction_label([1, 0, 0]) is None, mo.md("Complete Exercise 5b.1 to run this demonstration."))
    reference_slice = hu(pydicom.dcmread(ct_hdr[75].filename))
    _prone = reference_slice[::-1, ::-1]
    _iop_prone = np.array([-1, 0, 0, 0, -1, 0], float)
    _ipp_prone = patient_coordinates(ct_hdr[75], reference_slice.shape[1] - 1, reference_slice.shape[0] - 1)

    _fig, _axs = plt.subplots(1, 2, figsize=(10, 5))
    _axs[0].imshow(np.clip(_prone, -160, 240), cmap="gray")
    draw_orientation_labels(_axs[0], direction_label(_iop_prone[:3]), direction_label(_iop_prone[3:]))
    _axs[0].set_title(f"„HFP”: IOP={_iop_prone.astype(int).tolist()}\nIPP={np.round(_ipp_prone, 1).tolist()}", fontsize=9)
    _axs[1].imshow(np.clip(reference_slice, -160, 240), cmap="gray")
    draw_orientation_labels(_axs[1], "L", "P")
    _axs[1].set_title("After conversion to canonical orientation\nIOP=[1, 0, 0, 0, 1, 0]", fontsize=9)
    _fig.tight_layout()
    _fig
    return (reference_slice,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5b.2 - Canonical axial orientation

    Implement `to_canonical_orientation(arr, iop)` for axis-aligned axial inputs. Make columns increase towards left and rows towards posterior. Test with a small rectangular array whose corners contain distinct values. Predict the new position of one corner before running the function.
    """)
    return


@app.cell
def _(np):
    def to_canonical_orientation(arr, iop):
        r = np.round(np.asarray(iop[:3], float))
        c = np.round(np.asarray(iop[3:], float))
        # TODO
        return arr
    return (to_canonical_orientation,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.4 Project a slice onto a scout

    A localizer is a projection used to plan the scan. This scout includes IOP and IPP, which let us express the location of an axial plane relative to the scout grid. Its row and column spacings differ, so use both when displaying it.

    The output coordinates can be fractional and can lie beyond the image edges. Keep the fractional values when drawing a reference line and check the image bounds when sampling the scout.

    ### Exercise 5b.3 - Project a patient point to image indices

    In `lps_to_pixel(ds, P)`, subtract IPP from the LPS point P. Project that displacement onto the first and second orientation vectors, then divide by column and row spacing respectively. Return floating-point indices (column, row). Check the origin and a one-pixel step in each direction.
    """)
    return


@app.cell
def _(np):
    def lps_to_pixel(ds, P):
        """Return fractional column and row indices for an LPS point projected onto the image plane."""
        # TODO
        return None
    return (lps_to_pixel,)


@app.cell(hide_code=True)
def _(ct_hdr, mo):
    scout_slice = mo.ui.slider(0, len(ct_hdr) - 1, value=75, label="CT slice (k)", show_value=True)
    scout_slice
    return (scout_slice,)


@app.cell
def _(mo, ct_hdr, hu, scout_slice, lps_to_pixel, norm_pct, np, pet_hdr, plt, pydicom, scout):
    mo.stop(lps_to_pixel(scout, scout.ImagePositionPatient) is None, mo.md("Complete Exercise 5b.3 to run this demonstration."))
    from matplotlib.patches import Polygon

    def slice_outline_on_scout(ds_warstwy, topo):
        """Project the four slice corners onto the scout grid."""
        _R, _C = int(ds_warstwy.Rows), int(ds_warstwy.Columns)
        _iop = np.array(ds_warstwy.ImageOrientationPatient, float)
        _dy, _dx = (float(v) for v in ds_warstwy.PixelSpacing)
        _ipp = np.array(ds_warstwy.ImagePositionPatient, float)
        _corners = [_ipp + i * _dx * _iop[:3] + j * _dy * _iop[3:] for i, j in [(0, 0), (_C - 1, 0), (_C - 1, _R - 1), (0, _R - 1)]]
        return np.array([lps_to_pixel(topo, p) for p in _corners])

    _sdy, _sdx = (float(v) for v in scout.PixelSpacing)
    _fig, _axs = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1, 1]})
    _ax = _axs[0]
    _ax.imshow(norm_pct(scout.pixel_array), cmap="gray", aspect=_sdy / _sdx)
    for _k in range(0, len(ct_hdr), 5):
        _ax.add_patch(Polygon(slice_outline_on_scout(ct_hdr[_k], scout), closed=True, fill=False, ec="c", lw=0.4, alpha=0.6))
    for _d in (pet_hdr[0], pet_hdr[-1]):
        _ax.add_patch(Polygon(slice_outline_on_scout(_d, scout), closed=True, fill=False, ec="orange", lw=1.2, ls="--"))
    _ax.add_patch(Polygon(slice_outline_on_scout(ct_hdr[scout_slice.value], scout), closed=True, fill=False, ec="red", lw=2))
    _ax.set_xlim(0, scout.Columns - 1)
    _ax.set_ylim(scout.Rows - 1, 0)
    _ax.set_title("Scout: every fifth CT slice (cyan), PET bounds (orange), selected slice (red)", fontsize=9)
    _ax.axis("off")

    _ct = pydicom.dcmread(ct_hdr[scout_slice.value].filename)
    _axs[1].imshow(np.clip(hu(_ct), -1000, 400), cmap="gray")
    _axs[1].set_title(f"Slice k={scout_slice.value}, z = {float(_ct.ImagePositionPatient[2]):.1f} mm", fontsize=10)
    _axs[1].axis("off")
    _fig.tight_layout()

    _outside = sum(not (0 <= slice_outline_on_scout(d, scout)[:, 1].mean() <= scout.Rows - 1) for d in ct_hdr)
    {"CT slices outside the scout field": _outside, "plot": _fig}
    return (slice_outline_on_scout,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare how the reference marks appear on the frontal and lateral scouts. In each plot, point out the pixels corresponding to a slice at the end of the stack.
    """)
    return


@app.cell
def _(juno_hdr, juno_topo, norm_pct, slice_outline_on_scout, plt):
    from matplotlib.patches import Polygon as _Polygon

    _fig, _axs = plt.subplots(1, 2, figsize=(12, 6))
    for _ax, _t, _series_name in zip(_axs, juno_topo, ["lateral", "AP"]):
        _ax.imshow(norm_pct(_t.pixel_array, exclude_zeros=True), cmap="gray")
        for _k in range(0, len(juno_hdr), 10):
            _ax.add_patch(_Polygon(slice_outline_on_scout(juno_hdr[_k], _t), closed=True, fill=False, ec="c", lw=0.5))
        for _d, _column in ((juno_hdr[0], "lime"), (juno_hdr[-1], "red")):
            _ax.add_patch(_Polygon(slice_outline_on_scout(_d, _t), closed=True, fill=False, ec=_column, lw=2))
        _ax.set_xlim(0, _t.Columns - 1)
        _ax.set_ylim(_t.Rows - 1, 0)
        _ax.set_title(f"{_series_name} scout: first slice in green, last slice in red", fontsize=9)
        _ax.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.5 Build and invert a series affine

    A 4 × 4 affine maps homogeneous indices (i, j, k, 1) to patient coordinates. Its columns describe three index steps and the origin. A regular stack can include an in-plane shift per slice, which belongs in the third column.

    Test the affine with the origin and one index step along each axis. Then check an intermediate slice. These checks can expose swapped axes, reversed directions and irregular slice spacing.

    ### Exercise 5b.4 - Implement the series affine

    Complete `series_affine(dss)` for an ordered, regularly spaced series with at least two slices. Check that the affine maps the first and last slice origins to their recorded positions. Check an intermediate slice independently.
    """)
    return


@app.cell
def _(np):
    def series_affine(dss):
        # TODO: map (column, row, slice, 1) to patient coordinates.
        return None
    return (series_affine,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When does a single affine fail?

    Compare the predicted intermediate origins with the recorded origins. A linear step can fit both endpoints even when the gaps vary between slices.
    """)
    return


@app.cell
def _(mo, series_affine, ct_hdr, phantom_headers, head_headers, juno_hdr, np, pd):
    mo.stop(series_affine(ct_hdr) is None, mo.md("Complete Exercise 5b.4 to run this demonstration."))
    def _residual(hdr):
        _A = series_affine(hdr)
        _bl = [np.linalg.norm(_A @ [0, 0, k, 1] - [*map(float, d.ImagePositionPatient), 1]) for k, d in enumerate(hdr)]
        return max(_bl)

    pd.DataFrame(
        [
            {"ct_slices": _n, "slice count": len(_h), "maximum IPP residual [mm]": round(_residual(_h), 3),
             "det(A) [mm³ = voxel volume]": round(float(np.linalg.det(series_affine(_h)[:3, :3])), 3)}
            for _n, _h in [("Chest CT", ct_hdr), ("Phantom", phantom_headers), ("Whole-body CT", juno_hdr), ("Head CT (tilt, two thicknesses)", head_headers)]
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    Compare the residuals for the head series and the regular series. Identify which plot would let you reject the affine model for a particular series.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Map a PET voxel to CT

    Map the PET index to patient coordinates using the PET affine, then apply the inverse CT affine. Fractional coordinates are expected when grids differ.

    > **Think it through.** What information is lost if you round before applying the inverse affine?
    """)
    return


@app.cell
def _(hu, np, pet_hdr, pydicom):
    pet_vol = np.stack([hu(pydicom.dcmread(d.filename)) for d in pet_hdr])
    _slice_range = slice(len(pet_hdr) // 3, len(pet_hdr))  # Skip the lower slices in the abdominal region.
    _k, _j, _i = np.unravel_index(np.argmax(pet_vol[_slice_range]), pet_vol[_slice_range].shape)
    pet_max = (int(_k + _slice_range.start), int(_j), int(_i))
    pet_max_global = tuple(int(x) for x in np.unravel_index(np.argmax(pet_vol), pet_vol.shape))
    return pet_max, pet_max_global, pet_vol


@app.cell(hide_code=True)
def _(mo, pet_max, pet_vol):
    pk = mo.ui.slider(0, pet_vol.shape[0] - 1, value=pet_max[0], label="PET k", show_value=True)
    pj = mo.ui.slider(0, pet_vol.shape[1] - 1, value=pet_max[1], label="PET j", show_value=True)
    pi = mo.ui.slider(0, pet_vol.shape[2] - 1, value=pet_max[2], label="PET i", show_value=True)
    mo.hstack([pk, pj, pi])
    return pi, pj, pk


@app.cell
def _(mo, series_affine, ct_hdr, hu, np, pet_hdr, pet_max_global, pet_vol, pi, pj, pk, plt, pydicom):
    mo.stop(series_affine(ct_hdr) is None, mo.md("Complete Exercise 5b.4 to run this demonstration."))
    _A_ct, _A_pet = series_affine(ct_hdr), series_affine(pet_hdr)
    _P = _A_pet @ [pi.value, pj.value, pk.value, 1]
    _v = np.linalg.solve(_A_ct, _P)  # = inv(A_ct) @ P
    _kc = int(round(_v[2]))

    _fig, _axs = plt.subplots(1, 2, figsize=(12, 6))
    _axs[0].imshow(pet_vol[pk.value], cmap="hot", vmax=np.percentile(pet_vol, 99.9))
    _axs[0].plot(pi.value, pj.value, "c+", ms=20, mew=2)
    _axs[0].set_title(f"PET voxel (i={pi.value}, j={pj.value}, k={pk.value})", fontsize=10)
    if 0 <= _kc < len(ct_hdr):
        _axs[1].imshow(np.clip(hu(pydicom.dcmread(ct_hdr[_kc].filename)), -1000, 400), cmap="gray")
        _axs[1].plot(_v[0], _v[1], "r+", ms=20, mew=2)
    _axs[1].set_title(f"CT voxel (i={_v[0]:.1f}, j={_v[1]:.1f}, k={_v[2]:.2f})", fontsize=10)
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    {
        "LPS [mm]": np.round(_P[:3], 1).tolist(),
        "A_ct⁻¹ · A_pet (PET to CT voxel indices)": np.round(np.linalg.solve(_A_ct, _A_pet), 3).tolist(),
        "plot": _fig,
        "❓ global PET maximum": f"Find voxel {pet_max_global} with the sliders and identify its location on CT.",
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Convert LPS world coordinates to RAS

    DICOM uses LPS for these examples and nibabel reports NIfTI world axes using RAS labels. Negate the first two world coordinates by multiplying the affine on the left by diag(-1, -1, 1, 1). The array indices stay in the same order in this operation.
    """)
    return


@app.cell
def _(mo, series_affine, ct_hdr, np):
    mo.stop(series_affine(ct_hdr) is None, mo.md("Complete Exercise 5b.4 to run this demonstration."))
    import tempfile
    import nibabel as nib
    import SimpleITK as sitk

    _A = series_affine(ct_hdr)
    _sp = np.linalg.norm(_A[:3, :3], axis=0)
    _img = sitk.Image(4, 4, 4, sitk.sitkInt16)  # Use a small image to demonstrate the header geometry.
    _img.SetSpacing(tuple(_sp))
    _img.SetOrigin(tuple(_A[:3, 3]))
    _img.SetDirection(tuple((_A[:3, :3] / _sp).ravel()))
    with tempfile.TemporaryDirectory() as _tmp:
        sitk.WriteImage(_img, f"{_tmp}/header.nii")
        _nii = nib.load(f"{_tmp}/header.nii")
        _aff_nii = _nii.affine.copy()

    _A_ras = np.diag([-1, -1, 1, 1]) @ _A
    {
        "A_LPS (DICOM)": np.round(_A, 3).tolist(),
        "diag(-1,-1,1,1) · A_LPS": np.round(_A_ras, 3).tolist(),
        "affine from NIfTI (nibabel)": np.round(_aff_nii, 3).tolist(),
        "agree?": bool(np.allclose(_A_ras, _aff_nii, atol=1e-3)),
        "nib.aff2axcodes": nib.aff2axcodes(_aff_nii),
    }
    return (nib,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    The axis codes (L, P, S) mean positive index steps point left, posterior and superior. Check why converting the world-coordinate convention can preserve those physical directions.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.6 Geometry in multiframe objects

    Inspect the shared and per-frame functional groups. Shared metadata describes attributes applicable across frames. Frame-specific entries can identify the frame position, segment and source instance.

    Treat the frame index as a position in the encoded object. To associate a frame with a source image, follow the reference and check which segment it describes. Several segments can refer to the same source slice.
    """)
    return


@app.cell
def _(DATA, mo, pydicom):
    seg = pydicom.dcmread(DATA / "chest_petct" / "subject_hierarchy_export.SEG2022-08-16_163840.dcm")
    _sh = seg.SharedFunctionalGroupsSequence[0]
    _pf = seg.PerFrameFunctionalGroupsSequence[0]
    mo.md(
        f"""
    Find `PlanePositionSequence` and the source SOP Instance UID in the printed structure. Which fields could you compare to match a segmentation frame to its source slice?
    """
    )
    return (seg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5b.5 - Read frame positions

    Implement `frame_positions(ds)` to return one three-coordinate IPP row per frame. Use the per-frame Plane Position Sequence when available and otherwise check the shared group. Compare the row count with `NumberOfFrames`.
    """)
    return


@app.cell
def _(np):
    def frame_positions(ds):
        # TODO
        return np.zeros((int(ds.NumberOfFrames), 3))
    return (frame_positions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare source-UID matching with position matching in this SEG example. If two positions are very close, explain why source references provide stronger evidence of which instance was used.
    """)
    return


@app.cell
def _(ct_hdr, hu, np, pd, plt, pydicom, seg):
    _iop = np.array(ct_hdr[0].ImageOrientationPatient, float)
    _n = np.cross(_iop[:3], _iop[3:])
    _s_ct = np.array([np.dot(_n, np.array(d.ImagePositionPatient, float)) for d in ct_hdr])
    _slice_by_uid = {d.SOPInstanceUID: k for k, d in enumerate(ct_hdr)}

    _w = []
    for _f, _fr in enumerate(seg.PerFrameFunctionalGroupsSequence):
        _s = np.dot(_n, np.array(_fr.PlanePositionSequence[0].ImagePositionPatient, float))
        _w.append({
            "frame": _f,
            "segment": int(_fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber),
            "k (geometry)": int(np.argmin(np.abs(_s_ct - _s))),
            "distance [mm]": round(float(np.min(np.abs(_s_ct - _s))), 3),
            "k (UID)": _slice_by_uid.get(_fr.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID),
        })
    uid_mapping = pd.DataFrame(_w)

    _f0 = len(uid_mapping) // 2
    _k0 = int(uid_mapping.loc[_f0, "k (geometry)"])
    _fig, _ax = plt.subplots(figsize=(5, 5))
    _ax.imshow(np.clip(hu(pydicom.dcmread(ct_hdr[_k0].filename)), -1000, 400), cmap="gray")
    _ax.contour(seg.pixel_array[_f0], levels=[0.5], colors="lime")
    _ax.set_title(f"SEG frame {_f0} on CT slice k={_k0}", fontsize=10)
    _ax.axis("off")
    {
        "UID and geometry agreement": f"{(uid_mapping['k (geometry)'] == uid_mapping['k (UID)']).mean():.0%}",
        "frames per segment": uid_mapping.segment.value_counts().sort_index().to_dict(),
        "first eight rows": uid_mapping.head(8),
        "plot": _fig,
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5b.7 Projection images and field of view

    Magnification in projection images depends on the depth of the object. Compare the available spacing and calibration fields before drawing a physical conclusion from an image measurement.

    For a distance measurement on a projection image, check which plane the spacing represents. Objects at a different depth can appear larger or smaller because of magnification.

    > **Think it through.** Would the same object projected from a different distance cover the same number of pixels?
    """)
    return


@app.cell
def _(ct_hdr, phantom_headers, head_headers, juno_hdr, pd):
    pd.DataFrame(
        [
            {
                "ct_slices": _n,
                "Columns × Δx [mm]": round(int(_h[0].Columns) * float(_h[0].PixelSpacing[1]), 1),
                "ReconstructionDiameter": _h[0].get("ReconstructionDiameter"),
                "DataCollectionDiameter": _h[0].get("DataCollectionDiameter"),
                "first pixel centre IPP [mm]": [round(float(v), 1) for v in _h[0].ImagePositionPatient],
                "PositionReferenceIndicator": _h[0].get("PositionReferenceIndicator") or "—",
                "FrameOfReferenceUID": "…" + _h[0].FrameOfReferenceUID[-10:],
            }
            for _n, _h in [("Chest CT", ct_hdr), ("Whole-body CT", juno_hdr), ("Head CT", head_headers), ("Phantom", phantom_headers)]
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare collection and reconstruction diameters with the displayed field of view. Use IPP to locate the first reconstructed pixel centre in patient space.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Transfer exercise.** A volume arrives with a plausible shape and reversed left–right landmarks. List the headers, transformations and landmarks you would inspect in order.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. How would you detect an orientation label inconsistent with the image geometry?
    2. Why can an affine match the first and last slice origins while missing the intermediate ones?
    3. What would you compare before interpreting two fractional voxel coordinates as the same patient point?
    """)
    return


if __name__ == "__main__":
    app.run()
