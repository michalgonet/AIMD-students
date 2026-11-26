import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="07 · SEG and NIfTI")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    OUTPUTS = (mo.notebook_dir() / ".." / ".." / "outputs").resolve()
    OUTPUTS.mkdir(exist_ok=True)
    return DATA, OUTPUTS, mo, np, plt, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 7 - DICOM segmentation, NIfTI and archive services

    ## 7.1 Read a DICOM SEG

    A SEG object identifies segments and stores frames describing their masks. Inspect the example's segment definitions and source image references before overlaying the mask.

    Inspect which source instance and segment each frame refers to. An overlay can look anatomically plausible after a one-slice shift. Compare the source references and inspect slices near both ends of the mask.

    > **Predict.** If the first CT slice has no segmented pixels, can frame 0 still safely be assumed to correspond to CT slice 0?
    """)
    return


@app.cell
def _(DATA, mo, np, pydicom):
    @mo.cache
    def load_ct():
        dss = sorted(
            (pydicom.dcmread(f) for f in (DATA / "chest_petct").glob("ct-*.dcm")),
            key=lambda d: float(d.ImagePositionPatient[2]),
        )
        vol = np.stack([d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in dss])
        return vol, dss

    with mo.status.spinner("Loading CT…"):
        vol, ct_slices = load_ct()
    return ct_slices, vol


@app.cell
def _(DATA, np, ct_slices):
    import highdicom as hd

    seg_demo = hd.seg.segread(DATA / "chest_petct" / "subject_hierarchy_export.SEG2022-08-16_163840.dcm")
    demo_mask = seg_demo.get_pixels_by_source_instance(
        source_sop_instance_uids=[d.SOPInstanceUID for d in ct_slices],  # Use the same slice order as the CT volume.
        segment_numbers=list(seg_demo.get_segment_numbers()),
        combine_segments=True,  # Store segment IDs as integer labels.
        ignore_spatial_locations=True,
        assert_missing_frames_are_empty=True,  # Treat CT slices without SEG frames as empty.
    )
    {
        "SegmentationType": seg_demo.SegmentationType,
        "segments": [(n, seg_demo.get_segment_description(n).segment_label) for n in seg_demo.get_segment_numbers()],
        "NumberOfFrames (non-empty slices)": seg_demo.NumberOfFrames,
        "mask aligned to CT": demo_mask.shape,
        "slices with a label": f"{np.where(demo_mask.any(axis=(1, 2)))[0].min()}–{np.where(demo_mask.any(axis=(1, 2)))[0].max()}",
    }
    return hd, demo_mask


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    This SEG can omit empty slices and its frame order can differ from the CT order. Use the referenced SOP Instance UIDs to reconstruct a mask in the CT sequence. Compare the frame count with the CT slice count.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.2 Create a SEG from a teaching mask

    Follow the thresholding example to produce a candidate lung mask and associate it with the source slices. Examine one central slice and an end slice before export.

    A threshold selects voxels by intensity. The result may also include air outside the body, so inspect where the foreground lies before counting or exporting voxels. Record the method as part of the mask's provenance.

    > **Think it through.** Which regions outside the lungs might also satisfy an air-like HU threshold? How would you detect those failures in an overlay?
    """)
    return


@app.cell
def _(np, vol):
    from scipy import ndimage as ndi

    def largest_component(m):
        lab, n = ndi.label(m)
        if n == 0:
            return m
        dimensions = ndi.sum(m, lab, range(1, n + 1))
        return lab == (np.argmax(dimensions) + 1)

    body_mask = largest_component(vol > -500)  # Isolate the body from the table and surrounding air.
    body_mask = np.stack([ndi.binary_fill_holes(s) for s in body_mask])  # Fill enclosed holes inside the body mask.
    lung_mask = largest_component((vol < -400) & body_mask)  # Select low-HU voxels inside the body.
    lung_mask = ndi.binary_closing(lung_mask, iterations=2)
    lung_mask.sum()
    return (lung_mask,)


@app.cell(hide_code=True)
def _(mo, vol):
    seg_k = mo.ui.slider(0, vol.shape[0] - 1, value=75, label="Slice", show_value=True)
    seg_k
    return (seg_k,)


@app.cell
def _(demo_mask, plt, lung_mask, seg_k, vol):
    _fig, _axs = plt.subplots(1, 3, figsize=(15, 5))
    _axs[0].imshow(vol[seg_k.value], cmap="gray", vmin=-1000, vmax=400)
    _axs[0].contour(lung_mask[seg_k.value], levels=[0.5], colors="lime")
    _axs[0].set_title("example lung mask (axial)")
    _axs[1].imshow(vol[:, 256, :], cmap="gray", vmin=-1000, vmax=400, origin="lower", aspect=3.35)
    _axs[1].contour(lung_mask[:, 256, :], levels=[0.5], colors="lime")
    _axs[1].set_title("example lung mask (coronal)")
    _kd = int(demo_mask.any(axis=(1, 2)).nonzero()[0].mean())  # Centre of the labelled slice range.
    _axs[2].imshow(vol[_kd], cmap="gray", vmin=-160, vmax=240)
    _axs[2].contour(demo_mask[_kd], levels=[0.5, 1.5], colors=["red", "yellow"])
    _axs[2].set_title(f"Example DICOM SEG from file (slice {_kd})")
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(OUTPUTS, hd, lung_mask, ct_slices):
    from pydicom.sr.codedict import codes

    example_seg = hd.seg.Segmentation(
        source_images=ct_slices,
        pixel_array=lung_mask,  # Axes are (slice, row, column), in the source image order.
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=[
            hd.seg.SegmentDescription(
                segment_number=1,
                segment_label="Lungs and airways",
                segmented_property_category=codes.SCT.Organ,
                segmented_property_type=codes.SCT.Lung,  # SNOMED CT code 39607008
                algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
                algorithm_identification=hd.AlgorithmIdentificationSequence(
                    name="HU thresholding", version="1.0", family=codes.cid7162.ArtificialIntelligence
                ),
            )
        ],
        series_instance_uid=hd.UID(),
        series_number=900,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer="Lab AI in Medical Diagnosis",
        manufacturer_model_name="marimo-notebook",
        software_versions="1.0",
        device_serial_number="0",
        series_description="Lung segmentation (teaching example)",
    )
    seg_path = OUTPUTS / "lung_seg.dcm"
    example_seg.save_as(seg_path)
    {
        "saved to": str(seg_path),
        "frames": example_seg.NumberOfFrames,
        "file size [kB]": seg_path.stat().st_size // 1024,
        "same StudyInstanceUID as CT?": example_seg.StudyInstanceUID == ct_slices[0].StudyInstanceUID,
        "same FrameOfReferenceUID?": example_seg.FrameOfReferenceUID == ct_slices[0].FrameOfReferenceUID,
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 7.1 - Estimate mask volume

    Count the foreground voxels in `lung_mask`. Multiply by dx × dy × dz in cubic millimetres and divide by one million to obtain litres. Use the slice-centre spacing for this regular stack.

    **Worked example.** 100,000 voxels measuring 0.5 × 0.5 × 4 mm each occupy 0.1 L. Predict the error if the slice spacing in your calculation is twice its true value.
    """)
    return


@app.cell
def _(lung_mask, ct_slices):
    lung_volume_l = None  # TODO
    return (lung_volume_l,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.3 Export and inspect NIfTI

    NIfTI stores a voxel array and an affine that links voxel indices to world coordinates. Inspect the affine alongside the array shape. When saving this CT, transpose from the working (z, y, x) order to the corresponding (x, y, z) order and express the affine in RAS coordinates.

    Check geometry after export by mapping one voxel centre to world coordinates in both representations. Convert the world-coordinate convention before comparing the results, and check independently that the array contains the expected value at that voxel.

    > **Predict.** What changes when you negate the first two world coordinates? What changes when you transpose the array?
    """)
    return


@app.cell
def _(OUTPUTS, ct_slices):
    import SimpleITK as sitk
    import nibabel as nib

    _r = sitk.ImageSeriesReader()
    _r.SetFileNames([str(d.filename) for d in ct_slices])  # Use increasing z order for this series.
    sitk.WriteImage(_r.Execute(), str(OUTPUTS / "chest_ct.nii.gz"))

    nii = nib.load(OUTPUTS / "chest_ct.nii.gz")
    {
        "shape (nibabel)": nii.shape,
        "zoom (spacing)": tuple(round(float(z), 3) for z in nii.header.get_zooms()),
        "affine": nii.affine.round(2).tolist(),
        "axis orientation (aff2axcodes)": nib.aff2axcodes(nii.affine),
    }
    return nib, nii


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    SimpleITK's array export and this notebook's CT stack both use (z, y, x). The NIfTI export here uses (x, y, z). Check the actual axis codes with `nib.aff2axcodes` before assuming a particular orientation for a file.
    """)
    return


@app.cell
def _(nii, np, vol):
    _a = np.asarray(nii.dataobj).transpose(2, 1, 0)  # (x,y,z) -> (z,y,x)
    {"does the NIfTI match the volume after transposing?": bool(np.allclose(_a, vol))}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Try it.** Compare CT and mask orientation and overlay them on two planes. A matching array shape gives no information about origin, spacing or axis direction. Use a nearest-neighbour resample if the mask grid differs.
    """),
        kind="danger",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.4 RT Structure Set contours

    Inspect a contour expressed in patient coordinates. To rasterize it, choose the target image grid, map its vertices into that grid and fill the polygon on the corresponding plane.

    A contour describes a boundary in physical coordinates. A raster mask samples its interior on a chosen grid. A change in grid resolution can change the resulting voxel count, especially for small structures.

    > **Think it through.** What would happen if you interpreted coordinates in millimetres as pixel indices? Which metadata would you need to fix it?
    """)
    return


@app.cell
def _(pydicom):
    from pydicom.data import get_testdata_file

    rt = pydicom.dcmread(get_testdata_file("rtstruct.dcm"), force=True)
    _roi = {s.ROINumber: s.ROIName for s in rt.StructureSetROISequence}
    [
        {
            "ROI": _roi[c.ReferencedROINumber],
            "colour": list(c.ROIDisplayColor),
            "contours": len(c.ContourSequence),
            "geometry type": c.ContourSequence[0].ContourGeometricType,
            "first contour points (x, y, z mm)": [float(v) for v in c.ContourSequence[0].ContourData[:6]],
        }
        for c in rt.ROIContourSequence
    ]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7.5 Retrieve and store objects

    A PACS archives imaging objects. DIMSE uses services such as C-FIND for queries and C-STORE for storage. DICOMweb uses QIDO-RS for searches, WADO-RS for retrieval and STOW-RS for storage.

    Use study and series UIDs to identify the input and source instance UIDs to trace individual images. Recording these IDs with the derived result lets you reproduce what the model processed.

    **Scenario.** A model needs to locate a CT study, retrieve one series and return a derived SEG. Map each step to a DICOMweb operation, then name the UIDs you would log to trace the SEG back to the CT.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before the capstone.** Explain how you would distinguish an intensity conversion error from a mask alignment error when a quantitative result looks wrong.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. How can you identify the source slice for a SEG frame if empty frames were omitted?
    2. How would you test whether a NIfTI export preserved the physical location of one voxel?
    3. What grid information is required to convert a contour into a raster mask?
    """)
    return


if __name__ == "__main__":
    app.run()
