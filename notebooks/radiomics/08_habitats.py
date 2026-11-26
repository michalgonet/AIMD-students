import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R8 · Habitat imaging")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score, silhouette_score

    return KMeans, mo, ndi, np, pd, plt, roc_auc_score, silhouette_score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Block 8 — Habitat imaging: radiomics inside the tumour

    **About 20 minutes.**

    In Blocks 2–5 every feature was computed from the **whole** region of interest: one tumour, one mask, one number per feature. Even the texture features, which do look at how voxels are arranged, end with a single number for the entire tumour. That number tells us *that* a tumour is heterogeneous. It does not tell us **which kinds of tissue** the tumour contains, **how much** of each there is, or **where** each one lies.

    This matters because real tumours are not uniform. Some parts have a good blood supply and grow quickly. Other parts are far from the vessels, short of oxygen (*hypoxic*), and grow slowly. In the centre of a large tumour the cells often die completely, which is called *necrosis*. These regions contain different populations of cancer cells, and they respond differently to treatment. A well-known example is that hypoxic cells are much more resistant to radiotherapy than well-oxygenated cells, because radiotherapy needs oxygen to damage the DNA.

    In 2013, Gatenby, Grove and Gillies proposed looking at a tumour the way an ecologist looks at a landscape. A landscape consists of different **habitats** (forest, meadow, desert), and each habitat is home to different species. In the same way, a tumour consists of regions with different local conditions, and each region selects for different cancer cells. Their idea was that medical images can show these regions, because blood flow, cell density and dead tissue all change the image.

    **Habitat imaging** turns this idea into a method:

    1. divide the tumour into **subregions** ("habitats") made of voxels that have similar imaging properties;
    2. describe every habitat separately: how large it is, what its values are, and where it lies;
    3. use these habitat descriptions as features in a model, exactly as in Block 7.

    Habitat analysis has become one of the most active directions of radiomics, with published studies in glioblastoma and in breast, lung, liver, kidney, cervical and head-and-neck cancers, among others. In this short block we go through the method step by step on a simulated tumour, and then look at what can go wrong.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8.1 A tumour with three kinds of tissue

    Habitat imaging almost always uses **more than one image** of the same tumour, because one image alone often cannot tell two tissues apart. We simulate a tumour seen on two co-registered images (aligned voxel by voxel, as in Lab 1, Block 7):

    * **Contrast enhancement** (in HU), as on a CT scan after injection of contrast agent. Tissue with a good blood supply receives a lot of contrast agent and becomes bright. Tissue with a poor blood supply stays dark.
    * **The apparent diffusion coefficient (ADC)** (in 10⁻³ mm²/s), from diffusion-weighted MRI. It measures how freely water molecules can move. Where cells are densely packed, their membranes block the water, so the ADC is *low*. Where cells have died and their membranes have broken down, water moves freely, so the ADC is *high*.

    Our tumour contains three compartments. Look at how each compartment gets its own *combination* of the two values:

    | Compartment | Blood supply | Cells | Enhancement | ADC |
    |---|---|---|---|---|
    | well-perfused viable tumour | good | alive, dense | high (≈ 85 HU) | low (≈ 0.9) |
    | hypoxic viable tumour | poor | alive, dense | low (≈ 45 HU) | low (≈ 1.0) |
    | necrosis | none | dead | very low (≈ 20 HU) | high (≈ 2.2) |

    Notice that neither image alone separates all three compartments. On the enhancement image, hypoxic tissue and necrosis are both dark. On the ADC image, well-perfused tissue and hypoxic tissue both have a low ADC. Only the two images *together* separate all three. This is why habitat studies combine several images: CT phases, MRI sequences, or PET and CT.

    The values are simplified, but their order and size are realistic. The simulator puts the necrosis mostly in the centre and the well-perfused tissue mostly at the rim, as in real tumours, with irregular borders between them. It then adds mild blurring and noise. We work in 2D (one slice) to keep the pictures simple; real habitat studies do exactly the same in 3D.
    """)
    return


@app.cell
def _(ndi, np):
    TISSUES = {
        # compartment: (enhancement in HU, ADC in 10^-3 mm^2/s)
        "well-perfused": (85.0, 0.9),
        "hypoxic": (45.0, 1.0),
        "necrotic": (20.0, 2.2),
    }

    def _smooth_field(rng, shape, sigma):
        field = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
        return field / field.std()

    def make_tumour(rng, hypoxic=0.2, necrotic=0.25, size=96, enh_noise=8.0, adc_noise=0.12, enh_shift=0.0):
        """Simulate one tumour slice on two co-registered images.

        Returns the enhancement image, the ADC image, the tumour mask and the true
        compartment of every voxel (0 = well-perfused, 1 = hypoxic, 2 = necrotic, -1 = outside).
        ``enh_shift`` adds a constant to the enhancement image (a different scanner or contrast timing).
        """
        c = (size - 1) / 2
        yy, xx = np.mgrid[:size, :size] - c
        r = np.hypot(yy, xx)
        radius = rng.uniform(28, 38)
        mask = r < radius * (1 + 0.12 * _smooth_field(rng, (size, size), 6))
        mask = ndi.binary_fill_holes(mask)
        lab, _n = ndi.label(mask)
        mask = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1

        # A smooth "distance to the edge" field: low in the centre (far from the vessels), high at the rim.
        # The lowest values become necrosis, the next ones hypoxic tissue, the rest well-perfused tissue.
        field = (r / radius + 0.35 * _smooth_field(rng, (size, size), 5))[mask]
        order = np.argsort(field)
        n_vox = len(field)
        compartment = np.zeros(n_vox, int)
        compartment[order[: int(necrotic * n_vox)]] = 2
        compartment[order[int(necrotic * n_vox) : int((necrotic + hypoxic) * n_vox)]] = 1
        truth = np.full((size, size), -1)
        truth[mask] = compartment

        enh = np.full((size, size), 60.0)  # surrounding liver
        adc = np.full((size, size), 1.1)
        for k, (e, a) in enumerate(TISSUES.values()):
            enh[truth == k] = e
            adc[truth == k] = a
        enh = ndi.gaussian_filter(enh, 1.0) + 3 * _smooth_field(rng, (size, size), 3)
        enh = enh + enh_noise * rng.standard_normal((size, size)) + enh_shift
        adc = ndi.gaussian_filter(adc, 1.0) + 0.05 * _smooth_field(rng, (size, size), 3)
        adc = adc + adc_noise * rng.standard_normal((size, size))
        return enh.astype(np.float32), adc.astype(np.float32), mask, truth

    def voxel_features(enh, adc, mask, sigma=1.0):
        """One row per tumour voxel: (enhancement, ADC) after light smoothing."""
        return np.c_[ndi.gaussian_filter(enh, sigma)[mask], ndi.gaussian_filter(adc, sigma)[mask]]

    return TISSUES, make_tumour, voxel_features


@app.cell
def _(np, plt):
    def habitat_colors(k):
        """k colours from red (most enhancing) to blue (least enhancing)."""
        return plt.cm.RdYlBu(np.linspace(0.05, 0.95, k))

    def show_map(ax, background, mask, labels_2d, k, title):
        from matplotlib.colors import ListedColormap

        ax.imshow(background, cmap="gray", vmin=0, vmax=110)
        ax.imshow(np.ma.masked_where(~mask, labels_2d), cmap=ListedColormap(habitat_colors(k)), vmin=-0.5, vmax=k - 0.5, alpha=0.85)
        ax.set_title(title)
        ax.axis("off")

    return habitat_colors, show_map


@app.cell
def _(TISSUES, habitat_colors, make_tumour, np, plt, show_map):
    enh, adc, mask, truth = make_tumour(np.random.default_rng(3), hypoxic=0.2, necrotic=0.25)

    _fig, _axs = plt.subplots(1, 4, figsize=(16, 4.2))
    _axs[0].imshow(enh, cmap="gray", vmin=0, vmax=110)
    _axs[0].contour(mask, levels=[0.5], colors="yellow", linewidths=1)
    _axs[0].set_title("contrast enhancement (HU)")
    _axs[1].imshow(adc, cmap="gray", vmin=0.5, vmax=2.5)
    _axs[1].contour(mask, levels=[0.5], colors="yellow", linewidths=1)
    _axs[1].set_title("ADC (10⁻³ mm²/s)")
    show_map(_axs[2], enh, mask, truth, 3, "the truth: three compartments")
    for _a in _axs[:2]:
        _a.axis("off")
    _vals = [enh[truth == _k] for _k in range(3)]
    _axs[3].hist(_vals, bins=40, stacked=True, color=habitat_colors(3), label=list(TISSUES))
    _axs[3].axvline(enh[mask].mean(), color="black", ls="--", label=f"whole-tumour mean = {enh[mask].mean():.0f} HU")
    _axs[3].set_xlabel("enhancement (HU)")
    _axs[3].set_ylabel("voxels")
    _axs[3].legend(fontsize=8)
    _axs[3].set_title("enhancement histogram of the tumour")
    _fig.tight_layout()
    _fig
    return adc, enh, mask, truth


@app.cell(hide_code=True)
def _(enh, mask, mo, np):
    _mean = enh[mask].mean()
    _near = np.mean(np.abs(enh[mask] - _mean) < 5) * 100
    mo.md(rf"""
    Read the four panels from left to right. On the enhancement image the bright rim is the well-perfused tissue, and the darker centre contains both the hypoxic tissue and the necrosis, which look similar here. On the ADC image only the necrotic centre stands out as bright. The third panel shows the true compartments, which in a real patient we would never know.

    Now look at the histogram. The whole-tumour mean enhancement is **{_mean:.0f} HU**, but only **{_near:.0f} %** of the voxels have a value within ±5 HU of it. The mean describes the "average voxel", and in this tumour the average voxel barely exists: the tumour is a mixture of three tissues and the mean falls between them. This is the core argument for habitat imaging. Instead of summarising a mixture by one number, we first **separate the mixture into its components** and then describe each component.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8.2 The simplest habitats: thresholds on each image

    The first habitat studies, for example in glioblastoma (Zhou et al., 2014), used a very transparent rule. Each image is split into "high" and "low" with a threshold, and every voxel gets one of the 2 × 2 = 4 combinations. We do the same with a threshold of **65 HU** for the enhancement (halfway between well-perfused and hypoxic tissue) and **1.6** for the ADC (halfway between viable tissue and necrosis).

    Before thresholding we smooth both images slightly (a Gaussian filter with σ = 1 voxel). Without smoothing, the noise would push many single voxels across the threshold and the habitat map would look like salt and pepper. Smoothing replaces each voxel by a weighted average of its neighbourhood, so a voxel is assigned according to its surroundings rather than its own noisy value.

    The four combinations have a natural interpretation:

    | Enhancement | ADC | Interpretation |
    |---|---|---|
    | high | low | well-perfused, cellular tumour |
    | low | low | poorly perfused but cellular, probably hypoxic |
    | low | high | necrosis |
    | high | high | perfused but loose tissue, for example oedema; rare inside a tumour |
    """)
    return


@app.cell
def _(adc, enh, mask, np, pd, plt, show_map, truth, voxel_features):
    _f = voxel_features(enh, adc, mask)
    _rule = np.select(
        [(_f[:, 0] > 65) & (_f[:, 1] <= 1.6), (_f[:, 0] <= 65) & (_f[:, 1] <= 1.6), (_f[:, 0] <= 65) & (_f[:, 1] > 1.6)],
        [0, 1, 2],
        default=3,
    )
    _map = np.full(mask.shape, -1)
    _map[mask] = _rule
    _fig, _axs = plt.subplots(1, 2, figsize=(9, 4.2))
    show_map(_axs[0], enh, mask, _map, 4, "rule-based habitats (4 combinations)")
    show_map(_axs[1], enh, mask, truth, 3, "the truth")
    _fig.tight_layout()
    _names = ["high enh / low ADC", "low enh / low ADC", "low enh / high ADC", "high enh / high ADC"]
    _true = [np.mean(truth[mask] == _k) for _k in range(3)] + [0.0]
    _table = pd.DataFrame(
        {
            "habitat": _names,
            "share of tumour, found (%)": [round(100 * np.mean(_rule == _k), 1) for _k in range(4)],
            "share of tumour, true (%)": [round(100 * _t, 1) for _t in _true],
        }
    )
    _correct = np.mean(_rule == truth[mask]) * 100
    rule_result = (_fig, _table, _correct)
    return (rule_result,)


@app.cell(hide_code=True)
def _(mo, rule_result):
    _fig, _table, _correct = rule_result
    mo.vstack(
        [
            _fig,
            _table,
            mo.md(rf"""
    The rule assigns **{_correct:.0f} %** of the voxels to their true compartment; the errors are almost all at the borders between compartments, where the blurring mixes two tissues. The rule is easy to explain to a clinician, which is its main strength.

    Its weakness is that **somebody has to choose the thresholds**. Here we could put them exactly halfway between the true values because we built the simulation. In a real study the true values are unknown, they differ between scanners and MRI protocols, and with three or more images the number of combinations grows quickly (2³ = 8, 2⁴ = 16). This is why most current studies let the data decide where the habitats are, which is the next step.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8.3 Data-driven habitats: clustering the voxels

    The idea is to treat every voxel of the tumour as a **point in a feature space**. Here the space has two axes, enhancement and ADC, so each voxel becomes one dot in a scatter plot. Voxels of the same tissue have similar values and therefore form a cloud of dots. Finding the habitats then means finding these clouds. This is a *clustering* problem, and the most widely used algorithm for it in habitat studies is **k-means**.

    **How k-means works.** We choose the number of clusters *k* in advance. Then:

    1. place *k* cluster centres somewhere in the feature space (for example at *k* randomly chosen voxels);
    2. assign every voxel to the **nearest** centre;
    3. move every centre to the **mean** of the voxels assigned to it;
    4. repeat steps 2 and 3 until the assignment no longer changes.

    Two practical details:

    * **Standardise the features first.** Enhancement varies over about 70 HU and ADC over about 1.5 units. Without standardisation, the distance between voxels, and therefore the clustering, would be decided almost entirely by the enhancement. We z-score each feature (subtract its mean, divide by its standard deviation), as in Block 7.
    * **The cluster numbers are arbitrary.** k-means might call the necrosis "cluster 0" in one run and "cluster 2" in another. To make the maps readable, we always sort the habitats by their mean enhancement: habitat 1 (red) is the most enhancing and the last one (blue) the least.

    > **Predict.** We use three clusters. Will k-means find the three true compartments without being told anything about them? And what will happen with two clusters, or with five?
    """)
    return


@app.cell
def _(mo):
    k_slider = mo.ui.slider(2, 6, value=3, label="number of habitats k", show_value=True)
    k_slider
    return (k_slider,)


@app.cell
def _(KMeans, adc, enh, habitat_colors, k_slider, mask, np, pd, plt, show_map, truth, voxel_features):
    def cluster_habitats(features, k, seed=0):
        """k-means on z-scored features; habitats sorted from most to least enhancing."""
        z = (features - features.mean(0)) / features.std(0)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
        rank = np.empty(k, int)
        rank[np.argsort(-km.cluster_centers_[:, 0])] = np.arange(k)
        return rank[km.labels_]

    _k = k_slider.value
    _f = voxel_features(enh, adc, mask)
    _lab = cluster_habitats(_f, _k)
    _map = np.full(mask.shape, -1)
    _map[mask] = _lab
    _cols = habitat_colors(_k)

    _fig, _axs = plt.subplots(1, 3, figsize=(15, 4.4))
    _sub = np.random.default_rng(0).choice(len(_f), 1500, replace=False)
    _axs[0].scatter(_f[_sub, 0], _f[_sub, 1], c=_cols[_lab[_sub]], s=8)
    for _h in range(_k):
        _axs[0].scatter(*_f[_lab == _h].mean(0), marker="X", s=200, color=_cols[_h], edgecolor="black", linewidth=1.5)
    _axs[0].set_xlabel("enhancement (HU)")
    _axs[0].set_ylabel("ADC (10⁻³ mm²/s)")
    _axs[0].set_title("each dot is one voxel (X = cluster centre)")
    show_map(_axs[1], enh, mask, _map, _k, f"k-means habitats, k = {_k}")
    show_map(_axs[2], enh, mask, truth, 3, "the truth")
    _fig.tight_layout()

    _table = pd.DataFrame(
        {
            "habitat": [f"habitat {_h + 1}" for _h in range(_k)],
            "share of tumour (%)": [round(100 * np.mean(_lab == _h), 1) for _h in range(_k)],
            "mean enhancement (HU)": [round(_f[_lab == _h, 0].mean(), 1) for _h in range(_k)],
            "mean ADC": [round(_f[_lab == _h, 1].mean(), 2) for _h in range(_k)],
        }
    )
    _note = ""
    if _k == 3:
        _note = f"With k = 3, **{100 * np.mean(_lab == truth[mask]):.0f} %** of the voxels fall into the habitat that matches their true compartment."
    habitat_view = (_fig, _table, _note)
    return cluster_habitats, habitat_view


@app.cell(hide_code=True)
def _(habitat_view, mo):
    _fig, _table, _note = habitat_view
    mo.vstack([_fig, _table, mo.md(_note)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What to show with the slider:

    * **k = 3.** In the scatter plot the three clouds are clearly visible, and k-means puts one centre in each. The habitat map matches the true compartments very closely, and the table recovers the values of the three tissues. Nobody told the algorithm where the necrosis is; it found three groups of voxels with similar *combinations* of values.
    * **k = 2.** The algorithm makes the coarsest split: **dead against living tissue**. The necrotic centre becomes one habitat, and the well-perfused and the hypoxic tissue, which both have a low ADC, are mostly merged into the other. This is not wrong, just less detailed.
    * **k = 4, 5, 6.** The true clouds are now split into pieces. The extra habitats are mostly the **border zones** where two tissues are blurred together, or bands inside one tissue created by noise. They look convincing on the map, but they do not correspond to any biological compartment.

    This leads to the most important question of the method: **how many habitats are there really?**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choosing the number of habitats

    A common way to choose *k* is the **silhouette score**. For every voxel, it compares two distances: how close the voxel is to the other voxels of *its own* cluster (call it *a*), and how close it is to the voxels of the *nearest other* cluster (call it *b*). The silhouette of the voxel is (*b* − *a*) / max(*a*, *b*). It is close to **1** when the voxel sits deep inside its own cluster and far from the others, close to **0** when it lies on the border between two clusters, and negative when it seems to be in the wrong cluster. The average over all voxels describes how well separated the clusters are. We compute it for several values of *k* and look for the highest.

    We do this for our tumour and, for comparison, for a **homogeneous** tumour that contains only well-perfused tissue: there are no habitats to find in it.
    """)
    return


@app.cell
def _(cluster_habitats, enh, make_tumour, mask, np, plt, show_map, silhouette_score, adc, voxel_features):
    _enh0, _adc0, _mask0, _ = make_tumour(np.random.default_rng(4), hypoxic=0.0, necrotic=0.0)
    _ks = list(range(2, 7))
    _sil = {}
    for _name, (_e, _a, _m) in {"heterogeneous tumour (8.1)": (enh, adc, mask), "homogeneous tumour": (_enh0, _adc0, _mask0)}.items():
        _f = voxel_features(_e, _a, _m)
        _z = (_f - _f.mean(0)) / _f.std(0)
        _sil[_name] = [silhouette_score(_z, cluster_habitats(_f, _k), sample_size=3000, random_state=0) for _k in _ks]

    _fig, _axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    for _name, _v in _sil.items():
        _axs[0].plot(_ks, _v, "o-", label=_name)
    _axs[0].set_xlabel("number of habitats k")
    _axs[0].set_ylabel("mean silhouette score")
    _axs[0].set_ylim(0, 1)
    _axs[0].set_xticks(_ks)
    _axs[0].legend()
    _axs[0].set_title("how well separated are the habitats?")
    _lab0 = np.full(_mask0.shape, -1)
    _lab0[_mask0] = cluster_habitats(voxel_features(_enh0, _adc0, _mask0), 3)
    show_map(_axs[1], _enh0, _mask0, _lab0, 3, "homogeneous tumour, k = 3")
    _fig.tight_layout()
    silhouettes = _sil
    _fig
    return (silhouettes,)


@app.cell(hide_code=True)
def _(mo, silhouettes):
    _het = silhouettes["heterogeneous tumour (8.1)"]
    _hom = silhouettes["homogeneous tumour"]
    mo.md(rf"""
    Two lessons from this plot.

    **First, the score does not simply "find the truth".** For the heterogeneous tumour the highest silhouette is at k = 2 ({_het[0]:.2f}), slightly above k = 3 ({_het[1]:.2f}). The reason is visible in the scatter plot of 8.3: the necrotic voxels, with their high ADC, lie far away from all the living tissue, so splitting them off gives two extremely well-separated clusters. The split of the living tissue into well-perfused and hypoxic is real, but less pronounced, partly because the blurred border between them is filled with intermediate voxels. Both partitions are valid descriptions of the tumour at different levels of detail. In practice, *k* is chosen by combining such a statistic with biological reasoning, and many published habitat studies use between two and four habitats.

    **Second, k-means always returns k habitats, even when there are none.** The homogeneous tumour has a low silhouette at every *k* (about {min(_hom):.2f}–{max(_hom):.2f}), yet with k = 3 the algorithm still draws three neat habitats on the right. They are produced by noise and by the slow random variation of the image. A habitat map on its own never proves that habitats exist: always check how well separated they are, and whether they are reproducible.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8.4 From habitats to features: a small study

    So far we clustered one tumour at a time. This is called **patient-level** clustering, and it has a serious problem when we want to compare patients. If we cluster each tumour separately, "habitat 2" in one patient and "habitat 2" in another patient can be completely different tissues. In a tumour without necrosis, k = 3 will still produce three habitats, and the third one will not be necrosis.

    The solution used in most studies is **population-level** clustering. We pool the voxels of the tumours of *all* training patients and run k-means once on this pool. The resulting cluster centres then define the habitats for everybody: every voxel of every patient is assigned to the nearest of these shared centres. Now "habitat 2" means the same combination of values in every patient. Some methods combine both levels. Wu et al. (2016), for example, first cluster each tumour into many small, uniform pieces, and then cluster these pieces across the whole population.

    Once every voxel has a habitat, we can compute **habitat features**:

    * the **size of each habitat**, usually as a fraction of the tumour (for example "25 % of the tumour is habitat 3");
    * the usual **radiomic features computed inside each habitat** (first-order, texture), using the habitat as the mask;
    * the **spatial arrangement**: how many separate pieces a habitat has, or which habitats touch each other.

    **Our simulated study.** 80 patients with a tumour are treated with radiotherapy. The outcome is whether the tumour **recurs** locally. In the simulation, the probability of recurrence depends on the fraction of **hypoxic** tissue, because hypoxic cells are radioresistant. The necrotic fraction varies independently and has no effect. This rule is something *we* built into the simulation so that we know the truth; in a real study, the relation between habitats and outcome is exactly what is being tested.

    We fit population-level k-means with k = 3 on the pooled voxels, compute the three habitat fractions per patient, and compare them with whole-tumour features using the univariate AUC from Block 7. As in Block 7, each AUC is reported in the direction in which it is at least 0.5. In a real study the clustering would be fitted inside the cross-validation, on the training patients only, because the standardisation and the cluster centres are learned from the data; here we fit it once on all patients to keep the demonstration short.
    """)
    return


@app.cell
def _(KMeans, make_tumour, mo, np, voxel_features):
    with mo.status.spinner("Simulating 80 tumours and clustering their voxels..."):
        _rng = np.random.default_rng(42)
        cohort = []
        for _i in range(80):
            _h, _n = _rng.uniform(0.05, 0.4), _rng.uniform(0.0, 0.4)
            _e, _a, _m, _t = make_tumour(_rng, hypoxic=_h, necrotic=_n)
            _y = int(_rng.random() < 1 / (1 + np.exp(-12 * (_h - 0.22))))
            cohort.append({"enh": _e, "adc": _a, "mask": _m, "recurrence": _y, "true_hypoxic": _h, "true_necrotic": _n})

        _pooled = np.vstack([voxel_features(_c["enh"], _c["adc"], _c["mask"]) for _c in cohort])
        pop_mean, pop_sd = _pooled.mean(0), _pooled.std(0)
        _sample = _pooled[np.random.default_rng(0).choice(len(_pooled), 30000, replace=False)]
        pop_kmeans = KMeans(n_clusters=3, n_init=10, random_state=0).fit((_sample - pop_mean) / pop_sd)
        pop_rank = np.empty(3, int)
        pop_rank[np.argsort(-pop_kmeans.cluster_centers_[:, 0])] = np.arange(3)

    def assign_population_habitats(enh_img, adc_img, roi):
        """Habitat of every voxel, using the shared population centres."""
        z = (voxel_features(enh_img, adc_img, roi) - pop_mean) / pop_sd
        return pop_rank[pop_kmeans.predict(z)]

    return assign_population_habitats, cohort, pop_kmeans, pop_mean, pop_rank, pop_sd


@app.cell
def _(assign_population_habitats, cohort, np, pd, pop_kmeans, pop_mean, pop_rank, pop_sd, roc_auc_score):
    _centres = pop_kmeans.cluster_centers_ * pop_sd + pop_mean
    population_centres = pd.DataFrame(
        _centres[np.argsort(pop_rank)], columns=["enhancement (HU)", "ADC"], index=["habitat 1", "habitat 2", "habitat 3"]
    ).round(2)

    _rows = []
    for _c in cohort:
        _hab = assign_population_habitats(_c["enh"], _c["adc"], _c["mask"])
        _frac = np.bincount(_hab, minlength=3) / len(_hab)
        _rows.append(
            {
                "recurrence": _c["recurrence"],
                "habitat 1 fraction": _frac[0],
                "habitat 2 fraction": _frac[1],
                "habitat 3 fraction": _frac[2],
                "whole-tumour mean enhancement": _c["enh"][_c["mask"]].mean(),
                "whole-tumour mean ADC": _c["adc"][_c["mask"]].mean(),
                "whole-tumour SD of enhancement": _c["enh"][_c["mask"]].std(),
                "tumour area": _c["mask"].sum(),
            }
        )
    habitat_table = pd.DataFrame(_rows)
    _y = habitat_table["recurrence"]
    _auc = {_col: roc_auc_score(_y, habitat_table[_col]) for _col in habitat_table.columns[1:]}
    habitat_auc = pd.DataFrame(
        {"AUC": {_k: round(max(_v, 1 - _v), 3) for _k, _v in _auc.items()}, "higher in recurrences?": {_k: "yes" if _v >= 0.5 else "no" for _k, _v in _auc.items()}}
    )
    return habitat_auc, habitat_table, population_centres


@app.cell
def _(habitat_auc, habitat_table, mo, plt, population_centres):
    _fig, _axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for _ax, _col in zip(_axs, ["habitat 2 fraction", "whole-tumour mean enhancement"]):
        _groups = [habitat_table.loc[habitat_table.recurrence == _g, _col] for _g in (0, 1)]
        _ax.boxplot(_groups, tick_labels=["no recurrence", "recurrence"])
        _ax.set_title(_col)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md("**Population cluster centres** (shared by all patients):"),
            population_centres,
            mo.md("**Univariate AUC for predicting recurrence:**"),
            habitat_auc,
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(habitat_auc, mo):
    _a = habitat_auc["AUC"]
    mo.md(rf"""
    How to read the results:

    * The **population centres** land close to the three tissues of the simulation: habitat 1 is well-perfused tissue, habitat 2 is hypoxic tissue (low enhancement, low ADC) and habitat 3 is necrosis (low enhancement, high ADC). The clustering never saw the outcome or the true compartments.
    * The **fraction of habitat 2** predicts recurrence with an AUC of **{_a['habitat 2 fraction']:.2f}**. This is the habitat that matches the simulated biology.
    * The **whole-tumour mean enhancement** reaches only **{_a['whole-tumour mean enhancement']:.2f}**. The mean mixes the hypoxic tissue with the necrosis, and the necrosis, which has no effect on the outcome, adds variation that hides the signal. The whole-tumour SD and the mean ADC are even weaker. Note also the **tumour area**, with an AUC of {_a['tumour area']:.2f}: in our simulation the size of the tumour has no influence on the outcome at all, so this is pure chance. With only 80 patients, a feature can reach such an AUC by luck, which is one more reason for the strict validation of Block 7.
    * The habitat feature is also **easy to interpret**: "patients with a larger poorly perfused but cellular part of the tumour recur more often" is a statement a radiation oncologist can relate to biology, and could act on, for example by giving a higher dose to that part of the tumour. This interpretability is one of the main attractions of habitat imaging.

    Be careful with the conclusion. We built a simulation in which the outcome depends on one specific compartment, so it is no surprise that a method that isolates compartments wins. A model combining several whole-tumour features could partly recover the same information. Whether habitats beat whole-tumour radiomics in real patients has to be shown study by study, with the same validation rules as in Block 7.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8.5 What can go wrong

    Habitats are built from radiomic-style voxel values, so they inherit every reproducibility problem of Block 6, and add a few of their own. We show the most important one with a demonstration.

    **The habitat boundaries are fixed in absolute image values.** The population centres were learned on images from one scanner and one protocol. Suppose a second hospital injects the contrast agent with slightly different timing, so that all enhancement values are 15 HU higher. The tumours themselves are identical. We simulate the same ten tumours twice, with and without this shift, and assign them to habitats with the *same* population centres.
    """)
    return


@app.cell
def _(assign_population_habitats, enh, make_tumour, np, pd, plt, show_map):
    _fractions = {"original protocol": [], "enhancement +15 HU": []}
    _maps = {}
    for _i in range(10):
        for _name, _shift in [("original protocol", 0.0), ("enhancement +15 HU", 15.0)]:
            _e, _a, _m, _t = make_tumour(np.random.default_rng(1000 + _i), hypoxic=0.25, necrotic=0.2, enh_shift=_shift)
            _hab = assign_population_habitats(_e, _a, _m)
            _fractions[_name].append(np.bincount(_hab, minlength=3) / len(_hab))
            if _i == 0:
                _lab = np.full(_m.shape, -1)
                _lab[_m] = _hab
                _maps[_name] = (_e, _m, _lab)

    _fig, _axs = plt.subplots(1, 2, figsize=(9, 4.2))
    for _ax, (_name, (_e, _m, _lab)) in zip(_axs, _maps.items()):
        show_map(_ax, _e, _m, _lab, 3, _name)
    _fig.suptitle("the same tumour, the same population habitats")
    _fig.tight_layout()
    shift_table = pd.DataFrame(
        {_name: np.mean(_v, 0) * 100 for _name, _v in _fractions.items()},
        index=["habitat 1 (well-perfused) %", "habitat 2 (hypoxic) %", "habitat 3 (necrotic) %"],
    )
    shift_table["true value %"] = [55.0, 25.0, 20.0]
    shift_table = shift_table.round(1)
    _fig
    return (shift_table,)


@app.cell(hide_code=True)
def _(mo, shift_table):
    _h2 = shift_table.loc["habitat 2 (hypoxic) %"]
    mo.vstack(
        [
            shift_table,
            mo.md(rf"""
    With the original protocol the habitat fractions are close to the truth. With the shifted enhancement, part of the hypoxic tissue now looks "well-perfused" to the fixed centres, and the hypoxic habitat shrinks from **{_h2['original protocol']:.0f} %** to **{_h2['enhancement +15 HU']:.0f} %** of the tumour, although nothing changed in the patient. A model trained on the first hospital would systematically underestimate the hypoxic fraction in the second, which is the same problem as the external validation in Block 7.

    Other problems that are well documented in the literature:

    * **Registration.** With several images, every voxel must show the same piece of tissue in all of them. A misalignment of a few millimetres between, for example, an MRI sequence and a CT, or between PET and CT, moves voxels between habitats. Robustness to registration errors is therefore tested explicitly in good studies (Wu et al., 2016).
    * **The number of habitats** is a choice (8.3), and different choices give different features.
    * **Small habitats contain few voxels.** Texture features computed inside a habitat of a few dozen voxels are very unstable (Block 6). Habitat fractions are usually more robust than texture features inside habitats.
    * **Biological validation.** A habitat is a cluster of image values. Calling it "hypoxic" or "necrotic" is a hypothesis that needs evidence, for example image-guided biopsies from each habitat, or comparison with histology after surgery. Such validation is still rare.
    * **Standardisation.** Pipelines differ between studies (which images, which voxel features, which clustering algorithm, patient- or population-level). As with radiomics in general, most published habitat studies are retrospective and from a single centre.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Key takeaways of Block 8.**
    Whole-tumour features summarise a mixture of tissues by one number; habitat imaging first separates the mixture into subregions and then describes each one.
    A habitat is a group of voxels with a similar combination of values, usually from several co-registered images; one image alone often cannot separate the tissues.
    Habitats can be defined by thresholds (transparent, but the thresholds must be chosen) or by clustering, most often k-means on standardised voxel features.
    Clustering always returns as many habitats as you ask for; the number must be justified (for example with the silhouette score and biological reasoning) and its stability checked.
    Population-level clustering makes habitats comparable between patients; typical habitat features are habitat fractions, features inside each habitat, and their spatial arrangement.
    Habitats inherit all the reproducibility problems of radiomics, plus registration, and their biological meaning must be validated.
    """),
        kind="success",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Further reading

    * Gatenby RA, Grove O, Gillies RJ. Quantitative imaging in cancer evolution and ecology. *Radiology*. 2013;269(1):8–15. [PubMed 24062559](https://pubmed.ncbi.nlm.nih.gov/24062559/) — the ecological idea behind habitats.
    * Zhou M, Hall L, Goldgof D, et al. Radiologically defined ecological dynamics and clinical outcomes in glioblastoma multiforme: preliminary results. *Translational Oncology*. 2014;7(1):5–13. — habitats from combinations of MRI sequences.
    * Wu J, et al. Robust intratumor partitioning to identify high-risk subregions in lung cancer: a pilot study. *International Journal of Radiation Oncology, Biology, Physics*. 2016. [PubMed 27212196](https://pubmed.ncbi.nlm.nih.gov/27212196/) — two-level (patient and population) clustering of PET/CT, tested for robustness.
    * Habitat analysis in tumor imaging: advancing precision medicine through radiomic subregion segmentation. *Cancer Management and Research*. 2025. [PubMed 40190416](https://pubmed.ncbi.nlm.nih.gov/40190416/) — a recent review of clustering methods and clinical applications.
    """)
    return


if __name__ == "__main__":
    app.run()
