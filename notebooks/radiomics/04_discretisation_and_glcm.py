import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R4 · Discretisation and GLCM")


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
    # Lab 2 · Block 4 — Discretisation and the gray level co-occurrence matrix (GLCM)

    **About 45 minutes.** This is the central block of the lab: once you understand the GLCM, the other texture matrices in Block 5 are easy.

    ## 4.1 Why we need texture features

    In Block 2 we shuffled the voxels of a tumour and saw that **all first-order features stayed the same**. First-order features are blind to the *spatial arrangement* of intensities. But the arrangement is exactly what our eyes call **texture**: is the tissue smooth or grainy? Are bright and dark voxels mixed randomly, or organised in large patches, or in stripes?

    The four images below make the point. They contain **exactly the same values** — half of the pixels are dark (level 1) and half are bright (level 4) — so their histograms and all their first-order features are identical. Yet they look completely different.
    """)
    return


@app.cell
def _(np):
    _n = 16
    _rng = np.random.default_rng(3)
    _two_halves = np.where(np.arange(_n)[None, :] < _n // 2, 1, 4) * np.ones((_n, 1), int)
    _stripes = np.where((np.arange(_n)[None, :] // 2) % 2 == 0, 1, 4) * np.ones((_n, 1), int)
    _checker = np.where((np.add.outer(np.arange(_n), np.arange(_n))) % 2 == 0, 1, 4)
    _random = _rng.permutation(_two_halves.ravel()).reshape(_n, _n)
    same_histogram = {
        "two halves": _two_halves,
        "vertical stripes": _stripes,
        "checkerboard": _checker,
        "random": _random,
    }
    {name: np.bincount(img.ravel())[1:].tolist() for name, img in same_histogram.items()}
    return (same_histogram,)


@app.cell(hide_code=True)
def _(plt, same_histogram):
    _fig, _axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for _a, (_name, _img) in zip(_axs, same_histogram.items()):
        _a.imshow(_img, cmap="gray", vmin=1, vmax=4)
        _a.set_title(_name)
        _a.axis("off")
    _fig.suptitle("Same histogram (128 dark + 128 bright pixels), completely different texture")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To tell these images apart, a feature must look at **pairs (or groups) of neighbouring voxels**. In the "two halves" image, a dark pixel almost always has a dark neighbour. In the checkerboard, a dark pixel *always* has a bright neighbour to its right. In the random image, it's 50:50. The GLCM is a systematic way of counting exactly this.

    But before we can count pairs of gray levels, we need a small number of gray levels. That is **discretisation**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.2 Discretisation: from thousands of HU values to a few gray levels

    A CT voxel can have any of ~4000 HU values. If we built a table counting "how often is value *i* next to value *j*" for all of them, we would get a 4000 × 4000 table with 16 million cells, almost all empty — and the few counts would be dominated by noise (a liver voxel at 54 HU and one at 55 HU are not really different).

    So we first **group intensities into bins** and replace every voxel by the number of its bin, called its **gray level** (1, 2, 3, ..., $N_g$). There are two ways of choosing the bins:

    **Fixed bin width** (FBW): every bin covers the same intensity interval, e.g. 25 HU. The bins are anchored to the HU scale: with a width of 25, the edges are at ..., 0, 25, 50, 75, ... HU. The number of gray levels depends on the range of intensities in the ROI.
    * ✅ The same gray level means the same HU interval in every patient — the physical meaning of HU is preserved.
    * Recommended by IBSI for **CT** and **PET (SUV)**, which have calibrated units. PyRadiomics default: 25 HU.

    **Fixed bin count** (FBC): the range from the *minimum to the maximum of this particular ROI* is split into a fixed number of bins, e.g. 32.
    * ✅ Every ROI gets the same number of gray levels, regardless of its contrast.
    * ❌ Gray level 5 means something different in every patient (it depends on that ROI's min and max — a single outlier voxel changes all bins!).
    * Used for **MRI**, whose intensities have arbitrary units, usually after intensity normalisation.

    The formula for fixed bin width (as in PyRadiomics) is

    $$X_{b}(i) = \left\lfloor \frac{X(i)}{W} \right\rfloor - \left\lfloor \frac{\min(\mathbf{X})}{W} \right\rfloor + 1$$

    i.e. "which interval of width $W$ does the voxel fall into", shifted so that the lowest occupied bin is 1.

    Let us see this on a tiny example first.
    """)
    return


@app.cell
def _(np, ru):
    toy_hu = np.array([-12.0, 3.0, 24.0, 25.0, 49.0, 51.0, 74.9, 120.0])
    {
        "HU values": toy_hu.tolist(),
        "fixed bin width 25 HU": ru.discretize(toy_hu, bin_width=25).tolist(),
        "fixed bin width 50 HU": ru.discretize(toy_hu, bin_width=50).tolist(),
        "fixed bin count 4": ru.discretize(toy_hu, bin_width=None, bin_count=4).tolist(),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Check a few values by hand with the formula. With $W = 25$: the minimum is −12, $\lfloor -12/25 \rfloor = -1$. The voxel with 24 HU: $\lfloor 24/25 \rfloor - (-1) + 1 = 0 + 1 + 1 = 2$. The voxel with 25 HU: $\lfloor 25/25 \rfloor + 2 = 3$. So 24 and 25 HU end up in different gray levels — a bin edge lies between them — while 25 and 49 HU share a level. Discretisation always throws away some information.

    With fixed bin **count** = 4, the range [−12, 120] is split into four bins of 33 HU each — but if the maximum were 300 HU instead of 120, every bin would change. That is the fragility of fixed bin count.

    ### Discretisation on a real organ

    Choose an organ and a bin width. The left image shows the original CT (inside the mask), the right image shows the gray levels that texture features will actually see.
    """)
    return


@app.cell(hide_code=True)
def _(masks, mo):
    disc_organ = mo.ui.dropdown(list(masks), value="liver", label="Organ")
    disc_mode = mo.ui.radio(["fixed bin width", "fixed bin count"], value="fixed bin width", label="Method")
    disc_width = mo.ui.slider(5, 100, step=5, value=25, label="Bin width [HU]", show_value=True)
    disc_count = mo.ui.slider(2, 64, value=16, label="Bin count", show_value=True)
    mo.hstack([disc_organ, disc_mode, mo.vstack([disc_width, disc_count])], justify="start", gap=2)
    return disc_count, disc_mode, disc_organ, disc_width


@app.cell
def _(ct, disc_count, disc_mode, disc_organ, disc_width, masks, np, plt, ru):
    _m = masks[disc_organ.value]
    _z = int(np.argmax(_m.sum((1, 2))))  # the slice with the largest cross-section
    if disc_mode.value == "fixed bin width":
        _levels = ru.discretize_image(ct, _m, bin_width=disc_width.value)
    else:
        _levels = ru.discretize_image(ct, _m, bin_width=None, bin_count=disc_count.value)
    _img, _mk = ru.crop_to_mask(ct[_z], _m[_z], pad=3)
    _lev, _ = ru.crop_to_mask(_levels[_z], _m[_z], pad=3)
    _fig, _axs = plt.subplots(1, 2, figsize=(13, 5))
    _w = np.percentile(ct[_m], [1, 99])
    _axs[0].imshow(np.where(_mk, _img, np.nan), cmap="gray", vmin=_w[0], vmax=_w[1])
    _axs[0].set_title(f"{disc_organ.value}: original HU (slice {_z})")
    _lo, _hi = np.percentile(_levels[_m], [1, 99])
    _im = _axs[1].imshow(np.where(_mk, _lev, np.nan), cmap="viridis", interpolation="nearest", vmin=_lo, vmax=_hi)
    _axs[1].set_title(
        f"gray levels: N_g = {int(_levels.max())} in total,\n"
        f"98 % of voxels in levels {int(_lo)}–{int(_hi)} ({int(_hi - _lo) + 1} levels, colour range)"
    )
    _fig.colorbar(_im, ax=_axs[1], fraction=0.04)
    for _a in _axs:
        _a.axis("off")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Things to try and explain:

    * Liver with **25 HU**: the bulk of the liver falls into only about 6–8 gray levels (a few extra levels come from vessels and boundary voxels). The tissue looks like a mosaic of a few colours. This CT is fairly noisy (the SD inside the liver is ≈ 40 HU), so much of the pattern we see — and that texture features will measure — is *noise* crossing the bin edges.
    * Liver with **5 HU**: many more levels, and the texture follows finer intensity variations (and more noise).
    * Lung with 25 HU: many more levels than the liver, because the lung ROI spans a huge HU range (air, vessels, walls).
    * Switch to **fixed bin count** and compare liver and lung: both now have exactly the same $N_g$, but one gray level corresponds to a few HU in the liver and to tens of HU in the lung.

    > **Key point.** Texture features are computed on the gray-level image on the right, not on the CT on the left. Every texture value depends on the discretisation settings, which must always be reported.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.3 Building a GLCM by hand

    The **gray level co-occurrence matrix** (GLCM, introduced by Haralick in 1973 for satellite images!) answers one simple question:

    > *If I stand on a voxel with gray level $i$ and take one step in direction $\delta$, how often do I land on a voxel with gray level $j$?*

    The answer is a table $\mathbf{P}(i, j)$ with $N_g$ rows and $N_g$ columns. Let us build it for the classic 4 × 4 example, with gray levels 1–4, for the direction "one step to the right" ($\delta = (0, +1)$).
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
    **Step 1 — list all horizontal pairs** (left voxel → right voxel). Each row of 4 voxels gives 3 pairs, so there are 12 pairs in total:

    | row | pairs (i → j) |
    |---|---|
    | 1 | (1,1), (1,2), (2,2) |
    | 2 | (1,1), (1,2), (2,2) |
    | 3 | (1,3), (3,3), (3,3) |
    | 4 | (3,3), (3,4), (4,4) |

    **Step 2 — count them** in a 4 × 4 table: the pair (1,1) appears twice → $P(1,1) = 2$; (1,2) twice → $P(1,2) = 2$; (2,2) twice; (1,3) once; (3,3) three times; (3,4) once; (4,4) once.

    **Step 3 — make it symmetric.** The pair "1 then 2 to the right" is the same as "2 then 1 to the left". PyRadiomics counts both directions, i.e. it adds the matrix to its transpose: $\mathbf{P} \leftarrow \mathbf{P} + \mathbf{P}^T$. The diagonal doubles, and every off-diagonal count appears in both $(i,j)$ and $(j,i)$. Now there are 24 pairs.

    **Step 4 — normalise** to probabilities: $p(i,j) = P(i,j) / \sum P$. Now $p(i,j)$ is "the probability that a randomly chosen neighbouring pair has gray levels $i$ and $j$".

    The code below does exactly these steps with our helper function, so you can compare with your hand calculation.
    """)
    return


@app.cell
def _(pd, ru, toy):
    _labels = [1, 2, 3, 4]
    glcm_right_raw = ru.glcm_matrices(toy, offsets=[(0, 1)], symmetric=False)[0]
    glcm_right = ru.glcm_matrices(toy, offsets=[(0, 1)], symmetric=True)[0]
    _as_df = lambda m: pd.DataFrame(m.astype(int), index=[f"i={_l}" for _l in _labels], columns=[f"j={_l}" for _l in _labels])  # noqa: E731
    {
        "Step 2: counts (right only)": _as_df(glcm_right_raw),
        "Step 3: symmetric (right + left)": _as_df(glcm_right),
        "Step 4: probabilities p(i, j)": (glcm_right / glcm_right.sum()).round(3),
    }
    return (glcm_right,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How to read a GLCM

    This is the most useful picture to keep in your head:

    * The **diagonal** $(i = j)$ counts pairs of neighbours with *the same* gray level → **smooth, homogeneous** regions.
    * Cells **close to the diagonal** $(|i-j| = 1)$: neighbours that differ slightly → gentle variations.
    * Cells **far from the diagonal** (top-right, bottom-left corners): neighbours with very different gray levels → **sharp edges, high local contrast**, grainy texture.
    * A matrix with **a few large cells** → the image is made of a few repeated patterns (regular). A matrix with **many small cells** → many different combinations occur (complex, disordered).

    Let us now compute the GLCMs of the four "same histogram" images from 4.1, for the "right" direction.
    """)
    return


@app.cell
def _(np, plt, ru, same_histogram):
    _fig, _axs = plt.subplots(2, 4, figsize=(14, 7))
    for _k, (_name, _img) in enumerate(same_histogram.items()):
        _P = ru.glcm_matrices(_img, offsets=[(0, 1)])[0]
        _p = _P / _P.sum()
        _axs[0, _k].imshow(_img, cmap="gray", vmin=1, vmax=4)
        _axs[0, _k].set_title(_name)
        _axs[0, _k].axis("off")
        _axs[1, _k].imshow(_p, cmap="magma", vmin=0, vmax=0.6)
        for (_i, _j), _v in np.ndenumerate(_p):
            _axs[1, _k].text(_j, _i, f"{_v:.2f}", ha="center", va="center", color="white" if _v < 0.4 else "black", fontsize=9)
        _axs[1, _k].set_xticks(range(4), [1, 2, 3, 4])
        _axs[1, _k].set_yticks(range(4), [1, 2, 3, 4])
        _axs[1, _k].set_xlabel("j (neighbour)")
        _axs[1, _k].set_ylabel("i (voxel)")
    _fig.suptitle("Images (top) and their GLCM for the direction 'one step right' (bottom)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Only gray levels 1 and 4 are used, so only the four corners of each matrix are non-zero:

    * **Two halves**: almost all probability is on the diagonal (1–1 and 4–4). Only the single column where the halves meet contributes to the corners (1–4).
    * **Stripes (2 pixels wide)**: half the pairs are on the diagonal (within a stripe), half are off-diagonal (crossing a stripe boundary).
    * **Checkerboard**: *every* horizontal neighbour has the opposite colour → all probability is in the off-diagonal corners.
    * **Random**: roughly 25 % in each corner.

    The matrices are now different, so features computed from them will be different. Exactly what we wanted.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.4 From the matrix to numbers: GLCM features

    A matrix is still not a feature — we need to summarise it with single numbers. Each GLCM feature is a weighted sum over the matrix: it multiplies every probability $p(i,j)$ by a weight that depends on $i$ and $j$, and adds everything up. The weight decides *what* the feature looks for.

    | Feature | Formula | Weight is large when... | Interpretation |
    |---|---|---|---|
    | **Contrast** | $\sum_{i,j} (i-j)^2\, p(i,j)$ | far from the diagonal | big jumps between neighbours → high local contrast, grainy texture |
    | **Difference average** | $\sum_{i,j} \lvert i-j\rvert\, p(i,j)$ | far from the diagonal (linearly) | average size of the jump between neighbours |
    | **Homogeneity** (*Idm*, inverse difference moment) | $\sum_{i,j} \frac{p(i,j)}{1+(i-j)^2}$ | on the diagonal | neighbours are similar → smooth texture (the opposite of contrast) |
    | **Joint energy** (angular second moment) | $\sum_{i,j} p(i,j)^2$ | a few cells dominate | regular, orderly texture with few repeating pairs |
    | **Joint entropy** | $-\sum_{i,j} p(i,j)\log_2 p(i,j)$ | probability spread over many cells | complex, unpredictable texture |
    | **Correlation** | $\frac{\sum_{i,j} p(i,j)\, i\, j - \mu_x\mu_y}{\sigma_x\sigma_y}$ | — | linear dependence: if I know one voxel, can I predict its neighbour? Ranges from −1 to +1 |
    | **Cluster prominence / shade / tendency** | $\sum_{i,j} (i+j-\mu_x-\mu_y)^{4/3/2}\, p(i,j)$ | pairs far from the mean | groupings of voxels with similar values far from the average (asymmetry / clustering) |
    | **Autocorrelation** | $\sum_{i,j} i\,j\, p(i,j)$ | high gray levels | combined "brightness and coarseness" |

    ($\mu_x, \sigma_x$ are the mean and standard deviation of the row sums $p_x(i) = \sum_j p(i,j)$ — i.e. of the gray levels of the first voxel in the pair.)

    Let us check the most important ones on our toy matrix by hand. The symmetric toy GLCM has 24 pairs. The off-diagonal pairs are (1,2) ×4, (1,3) ×2, (3,4) ×2 (counting both orders). So

    $$\text{Contrast} = \frac{4\cdot 1^2 + 2 \cdot 2^2 + 2\cdot 1^2}{24} = \frac{4 + 8 + 2}{24} = 0.583$$
    """)
    return


@app.cell
def _(glcm_right, ru):
    _f = ru.glcm_features_from_matrix(glcm_right)
    {k: round(v, 3) for k, v in _f.items() if k in ["Contrast", "DifferenceAverage", "Idm", "JointEnergy", "JointEntropy", "Correlation"]}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The code gives the same contrast, 0.583. Now the four textures from 4.1 — **predict first**: which image will have the highest contrast? The highest homogeneity? Which one has correlation close to −1?
    """)
    return


@app.cell
def _(pd, ru, same_histogram):
    _keys = ["Contrast", "Idm", "JointEnergy", "JointEntropy", "Correlation"]
    pd.DataFrame(
        {
            _name: {k: v for k, v in ru.glcm_features_from_matrix(ru.glcm_matrices(_img, offsets=[(0, 1)])[0]).items() if k in _keys}
            for _name, _img in same_histogram.items()
        }
    ).T.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * **Checkerboard**: maximal contrast (every step is a jump from 1 to 4, $(4-1)^2 = 9$), homogeneity minimal, and **correlation = −1**: knowing a pixel, you know with certainty that its right neighbour is the *opposite*.
    * **Two halves**: small contrast (0.6 — only the one column where the halves meet contributes), high homogeneity (0.94) and correlation close to +1 (0.87): knowing a pixel, you can almost certainly predict that its neighbour is the same.
    * **Random**: correlation ≈ 0 — the neighbour is unpredictable, and joint entropy is the highest (all four combinations equally likely).
    * **Stripes**: in between.

    So four images with identical first-order features are now clearly separated by GLCM features. 🎉
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.5 Directions, distance and averaging

    So far we only used the direction "one step right". But the GLCM depends on the direction: in an image of **vertical stripes**, stepping right crosses stripes (high contrast) while stepping down stays in the same stripe (zero contrast). Try it below.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    direction = mo.ui.dropdown(
        {"→ right (0, 1)": (0, 1), "↓ down (1, 0)": (1, 0), "↘ diagonal (1, 1)": (1, 1), "↙ anti-diagonal (1, -1)": (1, -1)},
        value="→ right (0, 1)",
        label="Direction δ",
    )
    direction
    return (direction,)


@app.cell
def _(direction, pd, ru, same_histogram):
    _keys = ["Contrast", "Idm", "Correlation"]
    pd.DataFrame(
        {
            _name: {
                k: v
                for k, v in ru.glcm_features_from_matrix(ru.glcm_matrices(_img, offsets=[direction.value])[0]).items()
                if k in _keys
            }
            for _name, _img in same_histogram.items()
        }
    ).T.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For stripes, "right" gives high contrast but "down" gives zero contrast; for the checkerboard, the diagonal directions give zero contrast (diagonal neighbours have the same colour!).

    In medicine we usually **do not want features to depend on how the patient is oriented** in the scanner. A tumour rotated by 90° is the same tumour. Therefore the standard approach (PyRadiomics default) is:

    1. compute one GLCM for **each direction**: in 2D there are 4 unique directions (→, ↓, ↘, ↙ — the opposite directions are already included by symmetry); in 3D there are **13** unique directions (the 26 neighbours of a voxel in a 3 × 3 × 3 cube, divided by 2),
    2. compute every feature for every direction,
    3. **average** the feature over the directions.

    The result is (approximately) **rotation invariant**. The **distance** $d$ (how many voxels we step) is usually 1. Larger distances capture coarser patterns, but are rarely used.

    ⚠️ **Anisotropic voxels.** In our CT a step in x or y is 0.98 mm, but a step in z is **5 mm**. In 3D, the 13 directions therefore compare neighbours at very different physical distances — and the average mixes them up. This is one of the main reasons to resample images to isotropic voxels before computing 3D texture (Block 6), or alternatively to compute texture in 2D, slice by slice.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.6 GLCM on real organs

    Finally, the real thing: a 3D GLCM, 13 directions, distance 1, bin width 25 HU, features averaged over directions — exactly the PyRadiomics defaults. First, let us look at the GLCM itself for a solid organ and a lung lobe (summed over the 13 directions, shown on a log scale because the counts span several orders of magnitude).
    """)
    return


@app.cell
def _(ct, masks, np, plt, ru):
    _fig, _axs = plt.subplots(1, 2, figsize=(12, 5))
    for _a, _name in zip(_axs, ["liver", "lung_lower_lobe_right"]):
        _img, _m = ru.crop_to_mask(ct, masks[_name])
        _lev = ru.discretize_image(_img, _m, bin_width=25)
        _P = ru.glcm_matrices(_lev).sum(0)
        _im = _a.imshow(np.log10(_P / _P.sum() + 1e-7), cmap="magma", vmin=-7, vmax=0)
        _a.set_title(f"{_name}: GLCM, N_g = {_P.shape[0]} (log10 probability)")
        _a.set_xlabel("j")
        _a.set_ylabel("i")
    _fig.colorbar(_im, ax=_axs, fraction=0.03)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The liver uses fewer gray levels and its GLCM is a compact blob concentrated around the diagonal (neighbours within one or two gray levels of each other). The lung uses many more levels: most pairs lie near the diagonal in the low-HU corner (air next to air), but a wide "fan" stretches far from the diagonal — air voxels next to vessels or walls. That fan will produce a high contrast and high joint entropy.

    Now the features for all organs (this takes a couple of seconds):
    """)
    return


@app.cell
def _(ct, masks, pd, ru):
    glcm_table = pd.DataFrame({_name: ru.glcm_features(ct, _m, bin_width=25) for _name, _m in masks.items()}).T
    glcm_table[["Contrast", "Idm", "JointEnergy", "JointEntropy", "Correlation", "ClusterProminence"]].round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * **Lung lobes**: high contrast, high joint entropy, low joint energy — a heterogeneous mixture of air and soft-tissue structures.
    * **Liver, spleen, kidneys**: low contrast, high homogeneity, high joint energy — fairly uniform tissue at this bin width. Their correlation is low: at 25 HU bins, most of the remaining variation between neighbours is CT noise, which is not correlated between neighbours.
    * Left and right kidney have nearly identical values — again a nice sanity check.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 4.**
    Texture features need a small number of gray levels → discretisation (fixed bin width for CT, fixed bin count for MRI).
    The GLCM counts how often gray level *i* has neighbour *j*; the diagonal means "similar neighbours", far from the diagonal means "contrast".
    Each GLCM feature is a weighted sum over the matrix; the weight decides what it measures.
    Features are computed per direction and averaged (13 directions in 3D) to be rotation invariant — which assumes isotropic voxels.
    Every texture value depends on the bin width and the voxel size.
    """),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
