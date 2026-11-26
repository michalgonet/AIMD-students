import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="08 · Capstone")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import pydicom
    import matplotlib.pyplot as plt
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    MYSTERY = DATA / "final_task" / "mystery"
    MASKS = DATA / "final_task" / "masks_nifti"
    return MASKS, MYSTERY, mo, np, pd, plt, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 8 - Capstone: the mystery folder

    Start with the inventory and explain which series you chose. Work through the remaining tasks in order.

    Prepare the randomly named, extensionless files under `data/final_task/mystery/` for an imaging pipeline. Reuse the code and conventions from Blocks 2–7. Keep a short record of one check per task so someone else can reproduce your result.

    > **Opening question.** What is the first piece of evidence you would collect before trying to stack these files?
    """)
    return


@app.cell
def _():
    results = {
        "series_count": None,  # int
        "slice_count": None,  # int, slices in the axial CT series
        "spacing_xyz": None,  # (dx, dy, dz) w mm
        "manufacturer": None,  # str
        "kernel": None,  # str
        "z_span_mm": None,  # float, last slice z minus first slice z
        "liver_volume_ml": None,  # float (Task 5)
    }
    return (results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 1 - Build an index

    Read headers for every file, including files without an extension. In `inventory`, retain path, `SeriesInstanceUID`, modality, series description and image type. Summarize counts by UID and reconcile with the number of files. Fill `results["series_count"]`.

    Separate file discovery from image decoding. A header-only pass tells you how the files are organised and lets you choose which pixels are worth loading.

    > **Compare with a partner.** Which fields let you tell a CT scout from a CT stack?
    """)
    return


@app.cell
def _(MYSTERY, pd, pydicom):
    # TODO: index all file headers in MYSTERY.
    #       Group the rows by SeriesInstanceUID.
    inventory = pd.DataFrame()
    inventory
    return (inventory,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 2 - Assemble the axial CT volume

    Select the axial CT series from your inventory. Sort by projecting IPP onto the slice normal. Decode the pixels, apply each slice's rescale parameters and stack as `ct_vol[z, y, x]`. Keep the sorted datasets in `ct_dss`. Check that adjacent slice positions advance consistently and inspect a slice before continuing.

    Check geometry and intensities separately. Projected position differences tell you about ordering and spacing. Comparing a source slice converted independently to HU tells you about intensity scaling.
    """)
    return


@app.cell
def _(inventory, np, pydicom):
    # TODO: read the axial CT series and sort by IPP projected onto the slice normal.
    #       Convert each slice to HU and stack in (z, y, x) order with increasing z.
    ct_dss = []
    ct_vol = None
    return ct_dss, ct_vol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 3 - Report the acquisition and geometry

    Fill `results` with the slice count, spacing in (dx, dy, dz) order, manufacturer, reconstruction kernel and last-minus-first z span in millimetres. Derive these values from the selected series. Compare the z span with the number of centre-to-centre intervals.

    Check units and axis order in every reported field. Multiplying the number of intervals by their spacing gives the span between the first and last slice centres for a regular stack.

    ## Task 4 - Show three orthogonal views

    Display axial, coronal and sagittal views at centre 40 HU and width 400 HU. Use physical spacing for the aspect ratio. Add the same coronal plane in the lung window and explain one feature whose contrast changes.

    Pick an identifiable point and use the same `(z, y, x)` triplet to choose the three planes. Then compare the structure in both coronal windows while keeping the selected plane fixed.
    """)
    return


@app.cell
def _(ct_dss, ct_vol, plt):
    # TODO: plot the three soft-tissue views and the lung-window coronal view using physical aspect ratios.
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 5 - Align the liver mask and measure its volume

    Load `masks_nifti/liver.nii.gz`. Inspect its shape, affine and axis codes. Map to the CT array order and confirm that the physical grids agree. If a resampling step is needed, use nearest-neighbour interpolation for labels. Store the Boolean result in `liver_mask`, overlay it on two CT planes and report volume in mL in `results["liver_volume_ml"]`.

    Validate alignment before measuring. Compare a physical landmark or check known voxel centres in both affines, then use the overlay to see whether the mask follows the organ boundary.

    > **Think it through.** How could a flipped mask yield the same volume and still fail the overlay check?
    """)
    return


@app.cell
def _(MASKS, ct_vol, np):
    import nibabel as nib

    # TODO: load the liver mask and align it to the CT grid in (z, y, x) order.
    liver_mask = None
    return (liver_mask,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 6 - De-identify one teaching instance

    Apply the relevant metadata steps from Block 6 to a copy of the first CT instance. Inspect for burned-in text before deciding whether the image needs redaction. Save the result under `outputs/`, reopen it and check the identifying fields, file-meta UID consistency and readability of the pixels.

    Reopening the exported file lets you check what was actually written. Compare metadata values and decode the pixels again. Check the new instance UID against File Meta so references use a consistent identifier.

    **Wrap-up.** Show one automated check and one visual check. Explain what each would catch.
    """)
    return


@app.cell
def _(ct_dss):
    # TODO: de-identify a copy of the first CT instance, save it to outputs/ and reopen it for inspection.
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. What evidence would you record to justify your choice of CT series?
    2. What check could detect a volume with correct shape but wrong HU values?
    3. How would you diagnose a mask that has the expected volume but is visibly displaced on CT?
    """)
    return


if __name__ == "__main__":
    app.run()
