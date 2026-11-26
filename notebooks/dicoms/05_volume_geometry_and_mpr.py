import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="05 · Geometry and MPR")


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
    # Block 5 - From DICOM files to a 3D volume

    ## 5.1 Index the headers

    Read the headers, group by `SeriesInstanceUID`, then select a consistent axial CT series before decoding pixels. Use the modality and image type to recognise the scout and PET series.

    Before stacking, check that the candidate slices have compatible dimensions, orientation and in-plane spacing. Even within a selected series, repeated positions or unexpected differences deserve a closer look.

    > **Think it through.** Why would stacking every file in this folder produce a misleading volume?
    """)
    return


@app.cell
def _(DATA, pd, pydicom):
    def index_files(folder):
        rows = []
        for f in sorted(folder.iterdir()):
            try:
                d = pydicom.dcmread(f, stop_before_pixels=True)
            except Exception:  # noqa: BLE001 — Skip files that cannot be read as DICOM.
                continue
            ipp = d.get("ImagePositionPatient")
            rows.append(
                {
                    "file": f.name,
                    "Modality": d.get("Modality"),
                    "SeriesDescription": d.get("SeriesDescription"),
                    "SeriesInstanceUID": d.get("SeriesInstanceUID"),
                    "InstanceNumber": int(d.InstanceNumber) if "InstanceNumber" in d else None,
                    "z": float(ipp[2]) if ipp else None,
                }
            )
        return pd.DataFrame(rows)

    inventory = index_files(DATA / "chest_petct")
    (
        inventory.groupby(["SeriesInstanceUID", "Modality", "SeriesDescription"], dropna=False)
        .agg(files=("file", "count"), z_min=("z", "min"), z_max=("z", "max"))
        .reset_index()
        .assign(SeriesInstanceUID=lambda t: "…" + t.SeriesInstanceUID.str[-10:])
    )
    return (inventory,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.2 Sort slices in physical space

    Use the cross product of the two orientation vectors to obtain the slice normal. Project each `ImagePositionPatient` onto it, then sort by the projection. This gives slice order for a stack of parallel planes even when filenames are shuffled.

    Subtract adjacent projected positions after sorting. A nearly constant difference supports a regular stack. Look at zero or unusually large differences for possible repeats or gaps.

    > **Predict.** Why can sorting by the z coordinate alone fail for a sagittal stack?
    """)
    return


@app.cell
def _(inventory):
    ct_idx = inventory[inventory.SeriesDescription == "CT IMAGES"].reset_index(drop=True)
    ct_idx.head(6)[["file", "InstanceNumber", "z"]]
    return (ct_idx,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.3 Patient coordinates and spacing

    The positive patient axes are left, posterior and superior for these human datasets (LPS). `ImagePositionPatient` locates the centre of the first pixel. `ImageOrientationPatient` describes in-plane directions. `PixelSpacing` is ordered as row spacing, then column spacing.

    Spacing measures the centre-to-centre distance between samples. Slice thickness describes the nominal extent of each slice. Confusing the two changes the scale of reconstructed views and calculated volumes.

    > **Think it through.** Which spacing applies when the NumPy column index increases by one?

    [DICOM Image Plane Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)
    """)
    return


@app.cell
def _(DATA, ct_idx, mo, np, pydicom):
    @mo.cache
    def load_series(paths: tuple):
        dss = [pydicom.dcmread(p) for p in paths]
        iop = np.array(dss[0].ImageOrientationPatient, dtype=float)
        n = np.cross(iop[:3], iop[3:])
        dss.sort(key=lambda d: float(np.dot(n, np.array(d.ImagePositionPatient, dtype=float))))
        vol = np.stack(
            [d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in dss]
        )
        return vol, dss

    with mo.status.spinner("Loading the CT series…"):
        vol, ct_slices = load_series(tuple(str(DATA / "chest_petct" / p) for p in ct_idx.file))

    d0 = ct_slices[0]
    positions = np.array([float(d.ImagePositionPatient[2]) for d in ct_slices])
    slice_gaps = np.diff(positions)
    geometry = {
        "volume shape (Z, Y, X)": vol.shape,
        "IOP": [float(x) for x in d0.ImageOrientationPatient],
        "IPP of first slice": [float(x) for x in d0.ImagePositionPatient],
        "PixelSpacing [Δy, Δx]": [float(x) for x in d0.PixelSpacing],
        "SliceThickness": float(d0.SliceThickness),
        "slice-centre spacing (from IPP)": f"{slice_gaps.mean():.3f} ± {slice_gaps.std():.3f} mm",
        "PatientPosition": d0.PatientPosition,
    }
    geometry
    return d0, slice_gaps, ct_slices, vol, load_series


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    The example has a nominal thickness of 3.75 mm and centre-to-centre spacing of about 3.27 mm. The slices overlap. Predict the distortion in a coronal view if you use thickness as spacing, then compare both aspect ratios.
    """),
        kind="danger",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.4 Map a voxel index to millimetres

    Start at the first pixel centre. Add column index times column spacing along the first orientation vector and row index times row spacing along the second. Use NumPy indexing `[j, i]` for column i, row j.

    A NumPy index tells you where a value is stored. A patient coordinate tells you where the sample is in space. Use the latter to compare a landmark across images with different origins or sampling grids.

    **Worked example.** With origin (10, 20, 30), standard axial directions and spacing [2, 0.5], column 4 and row 3 map to (12, 26, 30) mm. What changes if you swap the spacing values?
    """)
    return


@app.cell(hide_code=True)
def _(mo, vol):
    vk = mo.ui.slider(0, vol.shape[0] - 1, value=75, label="k (slice)", show_value=True)
    vj = mo.ui.slider(0, vol.shape[1] - 1, value=256, label="j (row)", show_value=True)
    vi = mo.ui.slider(0, vol.shape[2] - 1, value=256, label="i (column)", show_value=True)
    mo.hstack([vk, vj, vi])
    return vi, vj, vk


@app.cell
def _(mo, np, ct_slices, vi, vj, vk, pixel_to_lps, vol):
    _p = pixel_to_lps(ct_slices[vk.value], vi.value, vj.value)
    mo.stop(_p is None, mo.md("Complete Exercise 5.2 to run the coordinate probe."))
    {
        "voxel (k, j, i)": (vk.value, vj.value, vi.value),
        "LPS position [mm]": np.round(_p, 2).tolist(),
        "HU": float(vol[vk.value, vj.value, vi.value]),
        "interpretation": f"{abs(_p[0]):.0f} mm {'left' if _p[0] > 0 else 'right'}, "
        f"{abs(_p[1]):.0f} mm {'posterior' if _p[1] > 0 else 'anterior'}, z = {_p[2]:.0f} mm",
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.5 Multiplanar reconstruction (MPR)

    For this aligned volume, the array is indexed `[k, j, i]`. Fix k for an axial view, j for coronal and i for sagittal. Use physical spacings for display aspect: the coronal vertical-to-horizontal ratio is dz/dx and the sagittal ratio is dz/dy.

    The coronal and sagittal views reuse samples from the volume. If the slices were acquired several millimetres apart, the through-plane direction can look coarser. Correct aspect restores physical proportions, while interpolation changes how the samples are displayed.

    > **Predict.** Which view will change if you move only the coronal slider? What will happen to the crosshairs?
    """)
    return


@app.cell
def _(d0, slice_gaps, plt, vol):
    _cor = vol[:, 256, :]
    _aspect = slice_gaps.mean() / float(d0.PixelSpacing[1])
    _fig, _axs = plt.subplots(1, 2, figsize=(12, 5))
    _axs[0].imshow(_cor, cmap="gray", vmin=-160, vmax=240, origin="lower")
    _axs[0].set_title("Unit aspect (assumes square pixels)")
    _axs[1].imshow(_cor, cmap="gray", vmin=-160, vmax=240, origin="lower", aspect=_aspect)
    _axs[1].set_title(f"Physical aspect = Δz/Δx = {_aspect:.2f}")
    for _a in _axs:
        _a.set_xlabel("i (x)")
        _a.set_ylabel("k (z)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    With ascending slice positions in this dataset, `origin="lower"` puts the superior end at the top in coronal and sagittal views. Check the array order before reusing this display convention.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Explore the linked MPR views

    Choose a distinctive point in one plane and follow the crosshairs to the other two. In pairs, take turns describing which index to change to reach a neighbouring structure.
    """)
    return


@app.cell(hide_code=True)
def _(mo, vol):
    mpr_window = mo.ui.dropdown(
        {"lung": (-600, 1500), "mediastinal": (40, 400), "bone": (400, 1800)},
        value="mediastinal",
        label="Window",
    )
    mpr_k = mo.ui.slider(0, vol.shape[0] - 1, value=75, label="axial (k)", show_value=True)
    mpr_j = mo.ui.slider(0, vol.shape[1] - 1, value=260, label="coronal (j)", show_value=True)
    mpr_i = mo.ui.slider(0, vol.shape[2] - 1, value=256, label="sagittal (i)", show_value=True)
    mo.hstack([mpr_window, mpr_k, mpr_j, mpr_i])
    return mpr_i, mpr_j, mpr_k, mpr_window


@app.cell
def _(d0, mpr_i, mpr_j, mpr_k, mpr_window, slice_gaps, plt, vol):
    def show_mpr(vol, dz, dy, dx, k, j, i, c, w):
        lo, hi = c - w / 2, c + w / 2
        fig, axs = plt.subplots(1, 3, figsize=(15, 5.5))
        kw = dict(cmap="gray", vmin=lo, vmax=hi)

        axs[0].imshow(vol[k], **kw, aspect=dy / dx)
        axs[0].axhline(j, c="c", lw=0.7)
        axs[0].axvline(i, c="m", lw=0.7)
        axs[0].set_title(f"axial  k={k}")
        lab0 = {"top": "A", "bottom": "P", "left": "R", "right": "L"}

        axs[1].imshow(vol[:, j, :], **kw, origin="lower", aspect=dz / dx)
        axs[1].axhline(k, c="y", lw=0.7)
        axs[1].axvline(i, c="m", lw=0.7)
        axs[1].set_title(f"coronal  j={j}")
        lab1 = {"top": "S", "bottom": "I", "left": "R", "right": "L"}

        axs[2].imshow(vol[:, :, i], **kw, origin="lower", aspect=dz / dy)
        axs[2].axhline(k, c="y", lw=0.7)
        axs[2].axvline(j, c="c", lw=0.7)
        axs[2].set_title(f"sagittal  i={i}")
        lab2 = {"top": "S", "bottom": "I", "left": "A", "right": "P"}

        for ax, lab in zip(axs, [lab0, lab1, lab2]):
            ax.set_xticks([])
            ax.set_yticks([])
            t = dict(transform=ax.transAxes, color="orange", fontsize=13, fontweight="bold", ha="center", va="center")
            ax.text(0.5, 0.97, lab["top"], **t)
            ax.text(0.5, 0.03, lab["bottom"], **t)
            ax.text(0.03, 0.5, lab["left"], **t)
            ax.text(0.97, 0.5, lab["right"], **t)
        fig.tight_layout()
        return fig

    _dy, _dx = (float(v) for v in d0.PixelSpacing)
    show_mpr(vol, slice_gaps.mean(), _dy, _dx, mpr_k.value, mpr_j.value, mpr_i.value, *mpr_window.value)
    return (show_mpr,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5.1 - Order the slices

    Complete `sort_slices(dss)` using projections on the slice normal. Compare the result for the input in its original order and reversed order, then inspect adjacent projected differences. Identify what a zero difference would mean.
    """)
    return


@app.cell
def _(np):
    def sort_slices(dss):
        # TODO
        return list(dss)
    return (sort_slices,)


@app.cell(hide_code=True)
def _(DATA, pydicom):
    head_slices = [
        pydicom.dcmread(path, stop_before_pixels=True)
        for path in sorted((DATA / "head_ct_tilt").glob("*.dcm"))
    ]
    return (head_slices,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5.2 - Locate a pixel

    Implement `pixel_to_lps(ds, i, j)` for column i and row j. Verify that (0, 0) returns the origin. Move one index at a time and check that each displacement has the expected direction and length.
    """)
    return


@app.cell
def _(np):
    def pixel_to_lps(ds, i, j):
        # TODO: compute the patient coordinates of the selected pixel centre.
        return None
    return (pixel_to_lps,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 5.3 - Measure physical dimensions

    Fill `dimensions_mm` with column count × column spacing, row count × row spacing, and the difference in z between the last and first slice centres in this axial series. The in-plane values include one pixel width per pixel. The through-plane value measures a centre-to-centre span. Explain why N uniformly spaced slice centres span (N − 1) intervals.
    """)
    return


@app.cell
def _(d0, ct_slices):
    dimensions_mm = (None, None, None)  # TODO
    return (dimensions_mm,)


@app.cell(hide_code=True)
def _(np, ct_slices):
    reference_positions = np.array([float(d.ImagePositionPatient[2]) for d in ct_slices])
    return (reference_positions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.6 Rebuild the volume with SimpleITK

    Compare the shape, spacing and position with your manual result. Match the selected series before comparing images.
    """)
    return


@app.cell
def _(DATA, ct_idx, inventory):
    import SimpleITK as sitk

    _uid = ct_idx.SeriesInstanceUID.iloc[0]
    _reader = sitk.ImageSeriesReader()
    _files = _reader.GetGDCMSeriesFileNames(str(DATA / "chest_petct"), _uid)
    _reader.SetFileNames(_files)
    ct_sitk = _reader.Execute()

    {
        "series count according to GDCM": len(sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(DATA / "chest_petct"))),
        "GetSize() (x, y, z)": ct_sitk.GetSize(),
        "GetSpacing() (x, y, z)": tuple(round(s, 4) for s in ct_sitk.GetSpacing()),
        "GetOrigin()": ct_sitk.GetOrigin(),
        "GetDirection()": ct_sitk.GetDirection(),
        "GetArrayFromImage shape (z, y, x)": sitk.GetArrayFromImage(ct_sitk).shape,
    }
    return ct_sitk, sitk


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    SimpleITK reports size in (x, y, z). `GetArrayFromImage` returns (z, y, x). Find the same voxel in both conventions and check its value.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.7 Resample to isotropic voxels

    The resampler samples the image on a new grid with equal spacing in all directions. Compare the number of samples and the physical field of view before and after resampling.

    Write down the target spacing, origin, direction and size before resampling. Use continuous interpolation for intensity images and nearest neighbour for categorical labels so the output keeps valid label values.

    > **Think it through.** What can interpolation change visually? What acquisition detail can it recover? Which interpolation would preserve discrete mask labels?
    """)
    return


@app.cell
def _(ct_sitk, sitk):
    def resample_volume(img, new_spacing=(1.5, 1.5, 1.5), interp=sitk.sitkLinear, tlo=-1024):
        old_spacing, old_size = img.GetSpacing(), img.GetSize()
        new_size = [int(round(r * s / n)) for r, s, n in zip(old_size, old_spacing, new_spacing)]
        return sitk.Resample(
            img, new_size, sitk.Transform(), interp, img.GetOrigin(), new_spacing, img.GetDirection(), tlo, img.GetPixelID()
        )

    ct_iso = resample_volume(ct_sitk)
    {"before": (ct_sitk.GetSize(), ct_sitk.GetSpacing()), "after": (ct_iso.GetSize(), ct_iso.GetSpacing())}
    return ct_iso, resample_volume


@app.cell
def _(ct_iso, plt, sitk):
    _a = sitk.GetArrayFromImage(ct_iso)
    _fig, _axs = plt.subplots(1, 3, figsize=(14, 4.5))
    for _ax, _img, _t in zip(
        _axs, [_a[_a.shape[0] // 2 + 20], _a[:, _a.shape[1] // 2, :], _a[:, :, _a.shape[2] // 2]], ["axial", "coronal", "sagittal"]
    ):
        _ax.imshow(_img, cmap="gray", vmin=-160, vmax=240, origin="lower" if _t != "axial" else "upper")
        _ax.set_title(f"{_t} — isotropic, unit aspect")
        _ax.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.8 Tilted planes and irregular spacing

    Inspect orientations and adjacent projected positions for the head series. A tilt changes how planes sit in patient space. Irregular separation means a constant step between slices cannot describe every slice origin.

    Plot recorded slice origins against their expected positions. A steady shift can be represented by the third column of an affine for a regular stack. Varying gaps leave residuals between recorded origins and a constant-step grid.
    """)
    return


@app.cell
def _(head_slices, np, plt):
    _iop = np.array(head_slices[0].ImageOrientationPatient, float)
    _n = np.cross(_iop[:3], _iop[3:])
    _s = np.array([np.dot(_n, np.array(d.ImagePositionPatient, float)) for d in head_slices])
    _z = np.array([float(d.ImagePositionPatient[2]) for d in head_slices])

    _fig, _ax = plt.subplots(figsize=(9, 3))
    _ax.plot(np.diff(_s), "o-", label="spacing along the normal")
    _ax.plot(np.diff(_z), "s--", label="change in IPP z", alpha=0.6)
    _ax.set_xlabel("adjacent slice pair")
    _ax.set_ylabel("mm")
    _ax.legend()
    _ax.set_title("spacing between adjacent slices")
    {
        "GantryDetectorTilt": head_slices[0].GantryDetectorTilt,
        "IOP": [round(float(v), 4) for v in head_slices[0].ImageOrientationPatient],
        "slice angle relative to the axial plane [°]": round(float(np.degrees(np.arccos(abs(_n[2])))), 2),
        "SliceThickness (varies)": sorted({float(d.SliceThickness) for d in head_slices}),
        "plot": _fig,
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare the naive stack with the reconstruction on a regular millimetre grid. Point out a visible distortion and link it to a geometric assumption in the naive version.
    """)
    return


@app.cell
def _(head_slices, np, plt, pydicom):
    from scipy.ndimage import map_coordinates

    _dss = [pydicom.dcmread(d.filename) for d in head_slices]
    _dss.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    _v = np.stack([d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in _dss]).astype(np.float32)
    _iop = np.array(_dss[0].ImageOrientationPatient, float)
    _c = _iop[3:]  # Tilted column direction, down the image.
    _dy = float(_dss[0].PixelSpacing[0])
    _y0 = float(_dss[0].ImagePositionPatient[1])
    _zk = np.array([float(d.ImagePositionPatient[2]) for d in _dss])
    _i = _v.shape[2] // 2
    _sag = _v[:, :, _i]  # (k, j)

    # Target y and z grid at 1 mm spacing.
    _ys = np.arange(_y0, _y0 + _v.shape[1] * _dy * _c[1], 1.0)
    _zs = np.arange(_zk.min() + _v.shape[1] * _dy * _c[2], _zk.max(), 1.0)
    _Y, _Z = np.meshgrid(_ys, _zs)
    _jf = (_Y - _y0) / (_dy * _c[1])  # fractional row index
    _zw = _Z - _jf * _dy * _c[2]  # z position of the plane through this point
    _kf = np.interp(_zw, _zk, np.arange(len(_zk)), left=-1, right=-1)  # fractional slice index
    _coronal = map_coordinates(_sag, [_kf, _jf], order=1, cval=-1024)
    _coronal[_kf < 0] = -1024

    _fig, _axs = plt.subplots(1, 2, figsize=(12, 5))
    _axs[0].imshow(_sag, cmap="gray", vmin=-100, vmax=200, origin="lower", aspect=np.diff(_zk).mean() / _dy)
    _axs[0].set_title("Stack with mean spacing")
    _axs[1].imshow(_coronal, cmap="gray", vmin=-100, vmax=200, origin="lower", aspect=1)
    _axs[1].set_title("Resampled in patient coordinates (1 mm)")
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.9 Optional - Overlay PET and CT

    A shared `FrameOfReferenceUID` lets you interpret both datasets in a common coordinate frame. The arrays can still have different origins, spacings, directions and shapes. Compare them after mapping to a common grid.

    > **Predict.** Will choosing the same index in both volumes locate the same patient point?
    """)
    return


@app.cell
def _(DATA, ct_sitk, inventory, sitk):
    _pet_uid = inventory[inventory.SeriesDescription == "PET AC"].SeriesInstanceUID.iloc[0]
    _r = sitk.ImageSeriesReader()
    _r.SetFileNames(_r.GetGDCMSeriesFileNames(str(DATA / "chest_petct"), _pet_uid))
    pet_sitk = _r.Execute()
    pet_on_ct = sitk.Resample(pet_sitk, ct_sitk, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    {
        "PET size and spacing": (pet_sitk.GetSize(), tuple(round(s, 2) for s in pet_sitk.GetSpacing())),
        "PET after resampling": (pet_on_ct.GetSize(), tuple(round(s, 2) for s in pet_on_ct.GetSpacing())),
    }
    return (pet_on_ct,)


@app.cell(hide_code=True)
def _(mo, vol):
    fusion_slice = mo.ui.slider(0, vol.shape[0] - 1, value=75, label="Slice", show_value=True)
    fusion_opacity = mo.ui.slider(0, 1, step=0.05, value=0.5, label="PET opacity", show_value=True)
    mo.hstack([fusion_slice, fusion_opacity])
    return fusion_opacity, fusion_slice


@app.cell
def _(fusion_opacity, fusion_slice, np, pet_on_ct, plt, sitk, vol):
    _pet = sitk.GetArrayFromImage(pet_on_ct)
    _p = _pet[fusion_slice.value]
    _fig, _ax = plt.subplots(figsize=(6, 6))
    _ax.imshow(vol[fusion_slice.value], cmap="gray", vmin=-160, vmax=240)
    _ax.imshow(np.ma.masked_less(_p, np.percentile(_pet, 99) * 0.15), cmap="hot", alpha=fusion_opacity.value,
               vmin=0, vmax=np.percentile(_pet, 99.9))
    _ax.set_title("CT + PET (Bq/ml)")
    _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** An overlay looks plausible even with the wrong spacing. Name a physical-coordinate check and a visual landmark check you would use before accepting it.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. When could sorting by one patient coordinate produce the wrong slice order?
    2. What does a large gap between consecutive projected positions suggest? How would you investigate it?
    3. Which spacing values determine aspect in a coronal view? What distortion would a unit aspect introduce?
    """)
    return


if __name__ == "__main__":
    app.run()
