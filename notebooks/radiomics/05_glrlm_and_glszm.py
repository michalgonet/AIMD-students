import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R5 · GLRLM and GLSZM")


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
    return ct, masks, mo, np, pd, plt, ru


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 5 — Run lengths and size zones (GLRLM and GLSZM)

    **About 30 minutes.**

    The GLCM looks at **pairs** of voxels. That is a very local view: it tells us whether neighbours are similar, but not *how far* the similarity extends. Is a homogeneous patch 2 voxels wide or 20 voxels wide? To answer that, we need features that look at **larger groups of voxels with the same gray level**. Two matrices do this:

    * **GLRLM** — *gray level run length matrix*: how long are the **straight lines** (runs) of identical gray level?
    * **GLSZM** — *gray level size zone matrix*: how big are the **connected blobs** (zones) of identical gray level?

    Both describe the **coarseness** of a texture: a *fine* texture (grainy, salt-and-pepper) has many short runs and small zones; a *coarse* texture (large patches) has long runs and large zones. Everything we learned about discretisation in Block 4 applies here too — the matrices are built on gray levels, not on HU.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.1 GLRLM by hand

    A **run** is a sequence of consecutive voxels, along one direction, that all have the same gray level. Its **length** is the number of voxels in the sequence. The GLRLM $\mathbf{P}(i, j)$ counts **how many runs of gray level $i$ have length $j$**. Rows = gray levels, columns = run lengths.

    We use the same 4 × 4 toy image as in Block 4, and the horizontal direction (→). Walk along each row and cut it wherever the gray level changes:
    """)
    return


@app.cell
def _(np):
    toy = np.array(
        [
            [1, 1, 2, 2],
            [1, 1, 2, 2],
            [1, 3, 3, 3],
            [3, 3, 4, 4],
        ]
    )
    toy
    return (toy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | row | values | runs (gray level, length) |
    |---|---|---|
    | 1 | 1 1 │ 2 2 | (1, 2), (2, 2) |
    | 2 | 1 1 │ 2 2 | (1, 2), (2, 2) |
    | 3 | 1 │ 3 3 3 | (1, 1), (3, 3) |
    | 4 | 3 3 │ 4 4 | (3, 2), (4, 2) |

    Count them into the matrix (rows $i$ = gray level 1–4, columns $j$ = run length 1–4):

    * gray level 1: one run of length 1, two runs of length 2,
    * gray level 2: two runs of length 2,
    * gray level 3: one run of length 2, one run of length 3,
    * gray level 4: one run of length 2.

    In total $N_r = 8$ runs, covering $N_p = 16$ voxels. Compare with the code:
    """)
    return


@app.cell
def _(pd, ru, toy):
    glrlm_toy = ru.glrlm_matrices(toy, offsets=[(0, 1)], n_levels=4)[0]
    pd.DataFrame(
        glrlm_toy.astype(int),
        index=[f"gray level {i}" for i in range(1, 5)],
        columns=[f"length {j}" for j in range(1, glrlm_toy.shape[1] + 1)],
    )
    return (glrlm_toy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### GLRLM features

    Again, each feature is a weighted sum over the matrix, divided by the number of runs $N_r$ (so it becomes an average over runs):

    | Feature | Formula | Meaning |
    |---|---|---|
    | **Short run emphasis (SRE)** | $\frac{1}{N_r}\sum_{i,j} \frac{P(i,j)}{j^2}$ | large when most runs are short → **fine** texture |
    | **Long run emphasis (LRE)** | $\frac{1}{N_r}\sum_{i,j} P(i,j)\, j^2$ | large when there are long runs → **coarse** texture, large homogeneous areas |
    | **Run percentage (RP)** | $\frac{N_r}{N_p}$ | runs per voxel: 1 if every run has length 1 (finest possible), small if runs are long |
    | **Gray level non-uniformity (GLN)** | $\frac{1}{N_r}\sum_i \left(\sum_j P(i,j)\right)^2$ | large when runs are concentrated in a few gray levels (not "uniformly" spread) |
    | **Run length non-uniformity (RLN)** | $\frac{1}{N_r}\sum_j \left(\sum_i P(i,j)\right)^2$ | large when most runs have the same length |
    | **Run entropy** | $-\sum_{i,j} p(i,j)\log_2 p(i,j)$ | how unpredictable is the (gray level, length) combination |
    | **Low / high gray level run emphasis** | $\frac{1}{N_r}\sum_{i,j} \frac{P(i,j)}{i^2}$ / $\frac{1}{N_r}\sum_{i,j} P(i,j)\, i^2$ | runs of dark / bright gray levels dominate |

    Let's compute SRE for the toy by hand. The runs have lengths 1, 2, 2, 2, 2, 3, 2, 2 (one run of length 1, six of length 2, one of length 3):

    $$\text{SRE} = \frac{1}{8}\left(\frac{1}{1^2} + 6\cdot\frac{1}{2^2} + \frac{1}{3^2}\right) = \frac{1}{8}(1 + 1.5 + 0.111) = 0.326 \qquad \text{RP} = \frac{8}{16} = 0.5$$

    Note: GLN and RLN (without "Normalized") grow with the number of runs, so — like Energy in Block 2 — they **grow with the size of the ROI**. The "Normalized" versions divide by $N_r$ once more and do not.
    """)
    return


@app.cell
def _(glrlm_toy, ru):
    {k: round(v, 3) for k, v in ru.glrlm_features_from_matrix(glrlm_toy, n_voxels=16).items()}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In 3D, PyRadiomics computes one GLRLM for each of the **13 directions** and averages the features, exactly like the GLCM.

    *(If you are curious how runs are found efficiently: open `glrlm_matrices` in `radiomics_utils.py`. It uses a trick — the number of runs with length ≥ L equals the number of voxels that are exactly L − 1 steps after the start of a run — so it never needs an explicit loop over voxels.)*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.2 GLSZM by hand

    A **zone** is a group of **connected** voxels with the same gray level — a blob. Unlike runs, zones have **no direction**: we look at all neighbours at once. In 2D, two pixels are connected if they touch by an edge or a corner (8 neighbours); in 3D by a face, an edge or a corner (26 neighbours). The GLSZM $\mathbf{P}(i, j)$ counts **how many zones of gray level $i$ have size $j$ voxels**.

    In the toy image:
    * gray level 1: the five pixels in the top-left (four in a square + one below) are all connected → **one zone of size 5**,
    * gray level 2: the 2 × 2 square top-right → **one zone of size 4**,
    * gray level 3: three pixels in row 3 and two in row 4 — the pixel at row 3/col 2 touches row 4/col 1 diagonally → **one zone of size 5**,
    * gray level 4: **one zone of size 2**.

    So there are only $N_z = 4$ zones. The image below colours each zone separately.
    """)
    return


@app.cell
def _(np, plt, ru, toy):
    from scipy import ndimage as ndi

    _zones = np.zeros_like(toy)
    _next = 1
    for _g in range(1, 5):
        _lab, _n = ndi.label(toy == _g, structure=np.ones((3, 3)))
        _zones[_lab > 0] = _lab[_lab > 0] + _next - 1
        _next += _n
    _fig, _axs = plt.subplots(1, 2, figsize=(8, 3.8))
    _axs[0].imshow(toy, cmap="gray", vmin=1, vmax=4)
    _axs[1].imshow(_zones, cmap="tab10", vmin=1, vmax=10)
    for (_i, _j), _v in np.ndenumerate(toy):
        _axs[0].text(_j, _i, _v, ha="center", va="center", color="red", fontsize=14)
        _axs[1].text(_j, _i, _v, ha="center", va="center", color="white", fontsize=14)
    _axs[0].set_title("gray levels")
    _axs[1].set_title("zones (one colour per zone)")
    for _a in _axs:
        _a.axis("off")
    glszm_toy = ru.glszm_matrix(toy, n_levels=4)
    _fig.tight_layout()
    _fig
    return glszm_toy, ndi


@app.cell
def _(glszm_toy, pd, ru):
    _table = pd.DataFrame(
        glszm_toy.astype(int),
        index=[f"gray level {i}" for i in range(1, 5)],
        columns=[f"size {j}" for j in range(1, glszm_toy.shape[1] + 1)],
    )
    _feats = {k: round(v, 3) for k, v in ru.glszm_features_from_matrix(glszm_toy, n_voxels=16).items()}
    _table, _feats
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The GLSZM features use **the same formulas as the GLRLM**, with "run length" replaced by "zone size" and $N_r$ by the number of zones $N_z$:

    * **Small area emphasis (SAE)** ↔ short run emphasis: many small zones → fine texture,
    * **Large area emphasis (LAE)** ↔ long run emphasis: large zones → coarse texture,
    * **Zone percentage (ZP)** $= N_z/N_p$ ↔ run percentage,
    * **Gray level non-uniformity**, **size zone non-uniformity**, **zone entropy**, **low/high gray level zone emphasis** — same ideas.

    A practical difference: zone sizes can be very large (a homogeneous region of thousands of voxels is a single zone), so LAE can take enormous values and is very sensitive to the ROI size and to small changes that merge or split zones.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.3 Fine versus coarse texture

    Now let us see these features in action on synthetic textures. We generate random noise and blur it with a Gaussian filter of width σ. **Small σ → fine, grainy texture; large σ → coarse texture with large patches.** The image is then discretised into 8 gray levels.

    > **Predict.** When you increase σ, what happens to: short run emphasis, long run emphasis, run percentage, small area emphasis, zone percentage? And to GLCM contrast?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    sigma = mo.ui.slider(0.0, 6.0, step=0.5, value=1.0, label="Blur σ (pixels)", show_value=True)
    sigma
    return (sigma,)


@app.cell
def _(mo, ndi, np, pd, plt, ru, sigma):
    _rng = np.random.default_rng(11)
    _noise = _rng.standard_normal((128, 128))
    _tex = ndi.gaussian_filter(_noise, sigma.value) if sigma.value > 0 else _noise
    _full = np.ones_like(_tex, dtype=bool)
    _lev = ru.discretize_image(_tex, _full, bin_width=None, bin_count=8)

    _rl_all = ru._average([ru.glrlm_features_from_matrix(m, _tex.size) for m in ru.glrlm_matrices(_lev)])
    _sz = ru.glszm_features_from_matrix(ru.glszm_matrix(_lev), _tex.size)
    _cm = ru._average([ru.glcm_features_from_matrix(m) for m in ru.glcm_matrices(_lev)])
    _summary = pd.Series(
        {
            "GLRLM ShortRunEmphasis": _rl_all["ShortRunEmphasis"],
            "GLRLM LongRunEmphasis": _rl_all["LongRunEmphasis"],
            "GLRLM RunPercentage": _rl_all["RunPercentage"],
            "GLSZM SmallAreaEmphasis": _sz["SmallAreaEmphasis"],
            "GLSZM LargeAreaEmphasis": _sz["LargeAreaEmphasis"],
            "GLSZM ZonePercentage": _sz["ZonePercentage"],
            "GLSZM number of zones": _sz["ZonePercentage"] * _tex.size,
            "GLCM Contrast": _cm["Contrast"],
        }
    ).round(3)
    _fig, _ax = plt.subplots(figsize=(4.5, 4.5))
    _ax.imshow(_lev, cmap="viridis", interpolation="nearest")
    _ax.set_title(f"σ = {sigma.value}, 8 gray levels")
    _ax.axis("off")
    mo.hstack([_fig, _summary.to_frame("value")], align="center")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    As σ grows, patches of the same gray level become larger: runs get longer and zones get bigger. **Short run emphasis, run percentage, small area emphasis and zone percentage decrease**; **long run emphasis and large area emphasis increase** (LAE explodes, because a single huge zone dominates). GLCM contrast also decreases — neighbouring pixels become more similar.

    This shows something important for later: **many texture features from different families measure almost the same underlying property** (here: coarseness). They will be strongly correlated with each other. That is the *redundancy* problem we will deal with in Block 7.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.4 Other texture families (for completeness)

    PyRadiomics implements two more matrix-based families. You do not need to know their formulas, but you should recognise the names:

    * **NGTDM** — *neighbouring gray tone difference matrix*: for every gray level, how different is a voxel from the **average of its neighbourhood**? Its features try to mimic human perception: **coarseness**, **busyness** (rapid changes), **complexity**, **strength**, **contrast**.
    * **GLDM** — *gray level dependence matrix*: for every voxel, **how many of its neighbours are "dependent"** (have a similar gray level, within a tolerance)? Features: small/large dependence emphasis, dependence non-uniformity, etc.

    ### The feature explosion

    Count what we have so far: shape (≈14), first-order (≈18), GLCM (≈24), GLRLM (16), GLSZM (16), NGTDM (5), GLDM (14) ≈ **107 features** in PyRadiomics. Then the same first-order and texture features are usually recomputed on **filtered images** — e.g. Laplacian of Gaussian at 5 scales and 8 wavelet decompositions (Block 6). That gives **more than 1000 features per ROI**, for typically 50–300 patients. More features than patients! Keep this number in mind — it is the root of most statistical problems in radiomics (Block 7).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5.5 GLRLM and GLSZM of real organs

    3D, 13 directions for GLRLM, 26-connectivity for GLSZM, bin width 25 HU — the PyRadiomics defaults.
    """)
    return


@app.cell
def _(ct, masks, pd, ru):
    _rows = {}
    for _name, _m in masks.items():
        _rl = ru.glrlm_features(ct, _m, bin_width=25)
        _sz = ru.glszm_features(ct, _m, bin_width=25)
        _rows[_name] = {
            "ShortRunEmphasis": _rl["ShortRunEmphasis"],
            "LongRunEmphasis": _rl["LongRunEmphasis"],
            "RunPercentage": _rl["RunPercentage"],
            "SmallAreaEmphasis": _sz["SmallAreaEmphasis"],
            "LargeAreaEmphasis": _sz["LargeAreaEmphasis"],
            "ZonePercentage": _sz["ZonePercentage"],
            "GrayLevelNonUniformity (GLSZM)": _sz["GrayLevelNonUniformity"],
            "GrayLevelNonUniformityNormalized (GLSZM)": _sz["GrayLevelNonUniformityNormalized"],
        }
    organ_size_table = pd.DataFrame(_rows).T
    organ_size_table.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Points for discussion:

    * In all organs **run percentage and short run emphasis are high (SRE ≈ 0.83–0.89)**: with 25 HU bins and the noise of this CT, most runs are only 1–2 voxels long. The texture we measure in solid organs is largely **noise texture**. This is very typical for CT radiomics and a reason for caution when interpreting texture as "biology".
    * Compare **GrayLevelNonUniformity** with its **normalized** version. The un-normalized one is huge for the liver and the large lung lobes and small for the kidneys — it largely reflects the **size** of the organ. The normalized version removes this effect.
    * **LargeAreaEmphasis** varies by orders of magnitude between organs — a sign of a feature that can be dominated by one or two big zones.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 5.**
    GLRLM counts straight runs of the same gray level; GLSZM counts connected zones of the same gray level.
    Short-run / small-area emphasis → fine texture; long-run / large-area emphasis → coarse texture.
    Many features from different families measure the same property (coarseness) — they are redundant.
    Un-normalized "non-uniformity" features grow with ROI size.
    In noisy CT, much of the measured texture of homogeneous organs is noise texture.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
