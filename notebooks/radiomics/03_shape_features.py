import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R3 · Shape features")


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
    ct, spacing, masks = ru.load_case(DATA / "radiomics")
    return ct, masks, mo, np, pd, plt, ru, spacing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 3 — Shape features

    **About 30 minutes.**

    Shape features describe the **size and the geometric form of the ROI**. They are computed **from the mask only** — the intensities of the image are never used. If you replaced the CT by an empty image, the shape features would not change at all.

    Why should shape matter in medicine? Radiologists have always used it:

    * **Size** is the most important single prognostic factor in oncology. Tumour stage (T in TNM) is largely defined by size, and treatment response is measured by changes in diameter (the RECIST criteria).
    * **Margins**: benign lesions tend to be round and smooth (they grow by pushing tissue aside), while malignant lesions are more often irregular, lobulated or *spiculated* (they infiltrate the surrounding tissue).
    * **Form**: an elongated structure may be a vessel rather than a nodule; a flat lesion may follow a pleural surface.

    Because shape features depend *only* on the mask, they also depend *completely* on the segmentation. A radiologist who draws a smooth outline and one who follows every small irregularity will produce very different "irregularity" values for the same lesion. Keep this in mind for Block 6.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.1 Building a few test shapes

    To understand what each shape feature measures, we will create five synthetic objects on a grid of 1 mm × 1 mm × 1 mm voxels, all with roughly similar volume:

    * a **sphere** — the "most compact" possible shape,
    * a **cube**,
    * a **cigar** (elongated ellipsoid) — like a vessel segment,
    * a **pancake** (flattened ellipsoid) — like a lesion spreading along a surface,
    * a **spiky ball** — a sphere with irregular spikes, a cartoon of a spiculated tumour.

    The code below creates them with simple formulas: a voxel belongs to the sphere if its distance from the centre is smaller than the radius, and so on.
    """)
    return


@app.cell
def _(np):
    _n = 64
    _c = (_n - 1) / 2
    _z, _y, _x = np.mgrid[:_n, :_n, :_n] - _c
    _r = np.sqrt(_z**2 + _y**2 + _x**2)

    # Spiky ball: the radius depends on the direction (theta, phi), with sharp bumps.
    _theta = np.arccos(np.clip(_z / (_r + 1e-9), -1, 1))
    _phi = np.arctan2(_y, _x)
    _spikes = 1 + 0.8 * np.clip(np.sin(6 * _theta) * np.cos(6 * _phi), 0, None) ** 3

    shapes = {
        "sphere": _r <= 14,
        "cube": (np.abs(_z) <= 11) & (np.abs(_y) <= 11) & (np.abs(_x) <= 11),
        "cigar": (_z / 28) ** 2 + (_y / 10) ** 2 + (_x / 10) ** 2 <= 1,
        "pancake": (_z / 6) ** 2 + (_y / 22) ** 2 + (_x / 22) ** 2 <= 1,
        "spiky ball": _r <= 11.5 * _spikes,
    }
    shape_spacing = (1.0, 1.0, 1.0)
    {name: int(m.sum()) for name, m in shapes.items()}
    return shape_spacing, shapes


@app.cell(hide_code=True)
def _(np, plt, shape_spacing, shapes):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def plot_mesh(ax, mask, spacing, title, step=1, color="tomato"):
        """Draw the marching-cubes surface of a mask in a 3D matplotlib axis."""
        from skimage.measure import marching_cubes

        _v, _f, _, _ = marching_cubes(np.pad(mask.astype(np.float32), 1), 0.5, spacing=spacing, step_size=step)
        ax.add_collection3d(Poly3DCollection(_v[_f], facecolors=color, edgecolors=color, linewidths=0, shade=True))
        _lo, _hi = _v.min(0), _v.max(0)
        _mid, _half = (_lo + _hi) / 2, (_hi - _lo).max() / 2
        for _set, _m in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], _mid):
            _set(_m - _half, _m + _half)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()

    _fig = plt.figure(figsize=(16, 3.6))
    for _k, (_name, _m) in enumerate(shapes.items()):
        _ax = _fig.add_subplot(1, 5, _k + 1, projection="3d")
        plot_mesh(_ax, _m, shape_spacing, _name)
    _fig.tight_layout()
    _fig
    return (plot_mesh,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.2 Volume: counting voxels versus measuring a surface

    There are two ways to measure the volume of a mask, and PyRadiomics reports both:

    * **VoxelVolume** $= N_v \cdot V_{voxel}$ — count the voxels and multiply by the volume of one voxel. Simple and exact for the *mask*, which is a stack of little bricks (think of a Lego model).
    * **MeshVolume** — first build a smooth **triangle mesh** of the surface with the *marching cubes* algorithm, then compute the volume enclosed by this mesh. Marching cubes places the surface *between* voxel centres (at the 0.5 level between "inside" = 1 and "outside" = 0), so it cuts the corners of the Lego bricks.

    Why do we need a mesh at all? Because the **surface area** of a Lego model is badly wrong: a smooth sphere built from cubes has a staircase surface, and the area of the staircase is about **1.5 times** larger than the true area — no matter how small the voxels are! (This is a famous result, similar to the "staircase paradox".) The mesh follows the true surface much better, so all features that use the surface area are computed from the mesh.

    Let us test this on a sphere of radius 10 mm, whose true volume and area we know from school:
    $V = \tfrac{4}{3}\pi r^3 = 4188.8\ \text{mm}^3$ and $A = 4\pi r^2 = 1256.6\ \text{mm}^2$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    voxel_size = mo.ui.dropdown(
        {"0.5 mm": 0.5, "1 mm": 1.0, "2 mm": 2.0, "3 mm": 3.0, "4 mm": 4.0}, value="1 mm", label="Isotropic voxel size"
    )
    voxel_size
    return (voxel_size,)


@app.cell
def _(mo, np, pd, plt, ru, voxel_size):
    def voxelised_sphere(radius_mm, voxel_mm):
        """Mask of a sphere sampled on a grid with the given voxel size."""
        _n = int(np.ceil(2 * radius_mm / voxel_mm)) + 4
        _coords = (np.arange(_n) - (_n - 1) / 2) * voxel_mm
        _z, _y, _x = np.meshgrid(_coords, _coords, _coords, indexing="ij")
        return _z**2 + _y**2 + _x**2 <= radius_mm**2

    def lego_area(mask, voxel_mm):
        """Area of the staircase surface: count voxel faces between inside and outside."""
        _p = np.pad(mask, 1)
        return sum(np.sum(_p != np.roll(_p, 1, axis=_ax)) for _ax in range(3)) * voxel_mm**2

    _rows = []
    for _vs in [0.5, 1.0, 2.0, 3.0, 4.0]:
        _m = voxelised_sphere(10, _vs)
        _f = ru.shape_features(_m, (_vs,) * 3)
        _rows.append(
            {
                "voxel size [mm]": _vs,
                "VoxelVolume": _f["VoxelVolume"],
                "MeshVolume": _f["MeshVolume"],
                "Lego (staircase) area": lego_area(_m, _vs),
                "Mesh SurfaceArea": _f["SurfaceArea"],
                "Sphericity": _f["Sphericity"],
            }
        )
    _rows.append(
        {
            "voxel size [mm]": "true value",
            "VoxelVolume": 4188.8,
            "MeshVolume": 4188.8,
            "Lego (staircase) area": 1256.6,
            "Mesh SurfaceArea": 1256.6,
            "Sphericity": 1.0,
        }
    )
    _table = pd.DataFrame(_rows).round(3)

    _m = voxelised_sphere(10, voxel_size.value)
    _mid = _m.shape[0] // 2
    _fig, _ax = plt.subplots(figsize=(4, 4))
    _ext = _m.shape[0] * voxel_size.value / 2
    _ax.imshow(_m[_mid], cmap="Blues", extent=(-_ext, _ext, -_ext, _ext))
    _ax.add_patch(plt.Circle((0, 0), 10, fill=False, color="red", lw=2))
    _ax.set_title(f"central slice, voxel {voxel_size.value} mm\nred = true sphere outline")
    mo.hstack([_table, _fig], align="center")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Read the table from top to bottom:

    * The **staircase area** stays around 1.5 × 1256.6 ≈ 1880 mm² even with the smallest voxels — it never converges to the true value. This is why we never compute surface area by counting voxel faces.
    * The **mesh area** is much closer to the truth, and gets better with smaller voxels.
    * With **large voxels** (3–4 mm) the sphere becomes a crude blob of a few dozen voxels. All shape features become unreliable — volume can be off by 10–20 %, sphericity too.

    **Practical consequence:** shape features of *small* lesions (a few voxels across) are dominated by the voxel grid, not by the biology. Many radiomics studies exclude lesions below a minimum size for this reason. And when patients are scanned with different slice thicknesses, the same lesion gets different shape values — another reason to resample all images to the same voxel size (Block 6).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.3 Surface-to-volume ratio and sphericity

    **SurfaceVolumeRatio** $= A / V$ (unit: 1/mm). An irregular object has a lot of surface for its volume, so a high ratio suggests irregularity. However, this ratio *also depends on size*: for a sphere $A/V = 3/r$, so small spheres have a higher ratio than large ones. It mixes up "small" and "irregular".

    **Sphericity** fixes this by comparing the object with a sphere *of the same volume*:

    $$\text{Sphericity} = \frac{\text{area of a sphere with volume } V}{\text{actual area } A} = \frac{\sqrt[3]{36\pi V^2}}{A}$$

    Among all shapes with a given volume, the sphere has the smallest surface area (that is why soap bubbles and raindrops are round). Therefore:
    * sphericity = **1** for a perfect sphere,
    * sphericity **< 1** for every other shape, and the more irregular or elongated the object, the lower the value,
    * it is **dimensionless** and does not depend on size — a small and a large sphere both have sphericity 1.

    > **Predict.** Order our five test shapes from the highest to the lowest sphericity. Then run the next cell. (Hint: a cube has sphericity ≈ 0.806.)
    """)
    return


@app.cell
def _(pd, ru, shape_spacing, shapes):
    shape_table = pd.DataFrame({_name: ru.shape_features(_m, shape_spacing) for _name, _m in shapes.items()}).T
    shape_table.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * The **sphere** has sphericity ≈ 0.92 instead of 1.00. Its radius is only 14 voxels, and the marching-cubes mesh is still slightly faceted, which adds a few percent of area. Even on a perfect sphere the voxel grid leaves a fingerprint — remember this when you see sphericity values of real lesions: 0.9 already means "practically round".
    * The **cube** gives ≈ 0.83, slightly above the theoretical 0.806, because the mesh cuts off its sharp edges and corners (making it a bit rounder).
    * The **cigar** and the **pancake** have lower sphericity (≈ 0.79 and ≈ 0.68) because they are stretched.
    * The **spiky ball** has the lowest sphericity (≈ 0.47): its spikes add a lot of surface without adding much volume. This is the property that radiomics papers use to quantify spiculated margins.

    Notice also that sphericity alone cannot tell the cigar from the pancake — both are "not round". For that we need the next group of features.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.4 Diameters, axes, elongation and flatness

    **Maximum3DDiameter** is the largest distance between any two points on the surface of the ROI — the length of the longest "stick" that fits inside the object's outline. It is the 3D cousin of the **longest axial diameter** that radiologists measure manually with a ruler tool for the RECIST criteria. (Computing it naively requires checking all pairs of mesh vertices, which is slow; our implementation first computes the convex hull, because the two farthest points always lie on it.)

    **Principal axes.** Imagine the ROI as a cloud of points (the voxel centres, in millimetres). *Principal component analysis* (PCA) finds three perpendicular directions: the direction in which the cloud is most spread (major axis), the most spread direction perpendicular to it (minor axis), and the remaining one (least axis). The spread along each direction is measured by an eigenvalue $\lambda_{major} \ge \lambda_{minor} \ge \lambda_{least}$ of the covariance matrix of the coordinates.

    * **MajorAxisLength** $= 4\sqrt{\lambda_{major}}$, and similarly *MinorAxisLength* and *LeastAxisLength*. They are size measures in mm (for a solid ellipsoid they are about 0.9 × the true axis lengths).
    * **Elongation** $= \sqrt{\lambda_{minor}/\lambda_{major}}$ — 1 if the two largest axes are equal, close to 0 if the object is a long thin cigar.
    * **Flatness** $= \sqrt{\lambda_{least}/\lambda_{major}}$ — 1 if the object is as thick as it is long, close to 0 for a flat pancake.

    Ratios such as elongation and flatness are independent of size: they describe the *form*.
    """)
    return


@app.cell
def _(plt, ru, shape_spacing, shapes):
    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _name, _m in shapes.items():
        _f = ru.shape_features(_m, shape_spacing)
        _ax.scatter(_f["Elongation"], _f["Flatness"], s=120)
        _ax.annotate(_name, (_f["Elongation"], _f["Flatness"]), xytext=(6, 6), textcoords="offset points")
    _ax.set_xlabel("Elongation  (minor / major)")
    _ax.set_ylabel("Flatness  (least / major)")
    _ax.set_xlim(0, 1.1)
    _ax.set_ylim(0, 1.1)
    _ax.plot([0, 1], [0, 1], color="gray", lw=0.5)
    _ax.set_title("Form map of the test shapes")
    _ax.grid(alpha=0.3)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The **form map** separates the shapes nicely: sphere, cube and spiky ball sit near (1, 1) — they are equally extended in all directions. The cigar has low elongation *and* low flatness (one long axis, two short ones). The pancake has high elongation (two long axes of equal length) but low flatness (one very short axis).

    > **A question to the audience.** Where on this map would you expect the aorta (a long tube) and the kidney (a bean) to lie?
    >
    > **Answer.** The aorta in our scan is a long tube, so it behaves like the cigar: one long axis and two short ones, which means low elongation and low flatness. The kidney is a compact bean that is somewhat longer than it is wide, so it should lie between the sphere and the cigar, with moderate elongation. We will check this on the real organs in the next section.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3.5 Shape features of real organs

    Now we compute the same features for the organ masks. Remember the voxel size of this CT: 0.98 × 0.98 × **5 mm**. Along the z axis the organ outline is a coarse staircase with 5 mm steps.
    """)
    return


@app.cell
def _(masks, pd, ru, spacing):
    organ_shape = pd.DataFrame({_name: ru.shape_features(_m, spacing) for _name, _m in masks.items()}).T
    organ_shape["MeshVolume [mL]"] = organ_shape["MeshVolume"] / 1000
    organ_shape[
        ["MeshVolume [mL]", "SurfaceArea", "Sphericity", "Maximum3DDiameter", "Elongation", "Flatness"]
    ].round(3)
    return (organ_shape,)


@app.cell(hide_code=True)
def _(masks, mo):
    organ_3d = mo.ui.dropdown(list(masks), value="kidney_left", label="Show organ in 3D")
    organ_3d
    return (organ_3d,)


@app.cell
def _(masks, organ_3d, organ_shape, plot_mesh, plt, ru, spacing):
    _m = ru.crop_to_mask(masks[organ_3d.value], masks[organ_3d.value])[1]
    _fig = plt.figure(figsize=(6, 5))
    _ax = _fig.add_subplot(111, projection="3d")
    _f = organ_shape.loc[organ_3d.value]
    plot_mesh(
        _ax,
        _m,
        spacing,
        f"{organ_3d.value}: sphericity {_f.Sphericity:.2f}, elongation {_f.Elongation:.2f}, flatness {_f.Flatness:.2f}",
        step=1 if _m.sum() < 60000 else 2,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Observations to discuss:

    * The **aorta** has by far the lowest elongation — in our crop it is a long tube running along z. This matches the form map.
    * The **kidneys** are compact beans with moderate elongation, and their two values (left/right) are very similar, as expected anatomically. Similar organs → similar features is a good sanity check.
    * The **liver** has low sphericity because of its complex form (lobes, notches for vessels and the gallbladder) — not because it is "malignant". Shape features must always be interpreted *relative to what is normal for that structure*.
    * Rotate the 3D view mentally: you can see the 5 mm "terraces" along z. They increase the surface area and therefore lower the sphericity of every organ in this scan. If the same patient were scanned with 1 mm slices, all sphericities would be higher. **Shape features are only comparable between images with the same voxel size.**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 3.**
    Shape features use only the mask, so they inherit every property of the segmentation.
    Surface area must be measured on a mesh, never by counting voxel faces.
    Sphericity compares the ROI with a sphere of the same volume; it is low for irregular, spiculated or elongated objects.
    Elongation and flatness tell *how* the object deviates from a ball.
    All shape features depend on the voxel size — small lesions and thick slices make them unreliable.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
