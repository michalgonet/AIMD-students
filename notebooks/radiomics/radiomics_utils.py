"""Helper functions for Lab 2 (radiomics).

Every function in this file is developed step by step, with explanations, in
the lab notebooks. The notebooks import this module so that later blocks can
reuse code written in earlier blocks without copying it.

The feature definitions follow PyRadiomics (https://pyradiomics.readthedocs.io)
and the Image Biomarker Standardisation Initiative (IBSI). We implement them
with numpy / scipy / scikit-image so that you can read every line and so that
the lab installs on any computer without a C compiler.

Conventions used throughout the lab
-----------------------------------
* Arrays are indexed ``[z, y, x]`` (slice, row, column), as in Lab 1.
* ``spacing`` is given in the same order: ``(dz, dy, dx)`` in millimetres.
* A *mask* is a boolean array of the same shape as the image. ``True`` marks
  voxels that belong to the region of interest (ROI).
* Discretised images ("gray levels") are integers starting at 1 inside the
  mask; 0 means "outside the mask".
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

# PyRadiomics adds this tiny number inside logarithms so that log(0) never happens.
EPS = np.spacing(1)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_case(data_dir: str | Path):
    """Load the teaching CT and its organ masks from ``data/radiomics``.

    Returns
    -------
    ct : float32 array [z, y, x] in Hounsfield units
    spacing : tuple (dz, dy, dx) in mm
    masks : dict organ name -> bool array [z, y, x]
    """
    import SimpleITK as sitk

    data_dir = Path(data_dir)
    img = sitk.ReadImage(str(data_dir / "ct.nii.gz"))
    ct = sitk.GetArrayFromImage(img).astype(np.float32)
    dx, dy, dz = img.GetSpacing()
    masks = {}
    for f in sorted((data_dir / "masks").glob("*.nii.gz")):
        masks[f.name.removesuffix(".nii.gz")] = sitk.GetArrayFromImage(sitk.ReadImage(str(f))) > 0
    return ct, (dz, dy, dx), masks


def crop_to_mask(image: np.ndarray, mask: np.ndarray, pad: int = 1):
    """Cut out the bounding box of the mask (plus ``pad`` voxels) to save time."""
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return image[sl], mask[sl]


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------
def discretize(values: np.ndarray, bin_width: float | None = 25.0, bin_count: int | None = None) -> np.ndarray:
    """Map intensities to integer gray levels 1, 2, 3, ...

    * Fixed bin width (default, recommended for CT): every bin spans the same
      number of HU. Bin edges are aligned to multiples of ``bin_width``.
    * Fixed bin count: the range [min, max] of *this* ROI is split into
      ``bin_count`` equal bins.
    """
    values = np.asarray(values, dtype=float)
    if bin_count is not None:
        edges = np.histogram(values, bins=bin_count)[1]
        edges[-1] += 1  # make sure the maximum falls inside the last bin
    else:
        low = values.min() - (values.min() % bin_width)
        high = values.max() + 2 * bin_width
        edges = np.arange(low, high, bin_width)
    return np.digitize(values, edges).astype(np.int64)


def discretize_image(image, mask, bin_width=25.0, bin_count=None) -> np.ndarray:
    """Discretise only the voxels inside ``mask``; voxels outside get level 0."""
    levels = np.zeros(image.shape, dtype=np.int64)
    levels[mask] = discretize(image[mask], bin_width=bin_width, bin_count=bin_count)
    return levels


# ---------------------------------------------------------------------------
# First-order (histogram) features
# ---------------------------------------------------------------------------
def first_order_features(image, mask, voxel_volume: float = 1.0, bin_width: float = 25.0, bin_count=None) -> dict:
    """Features that only look at the *list* of intensities inside the ROI.

    The spatial arrangement of the voxels is ignored completely: shuffling the
    voxels inside the mask would not change any of these numbers.
    """
    x = image[mask].astype(float)
    n = x.size
    mean = x.mean()
    dev = x - mean
    m2 = np.mean(dev**2)
    m3 = np.mean(dev**3)
    m4 = np.mean(dev**4)
    p10, p25, p50, p75, p90 = np.percentile(x, [10, 25, 50, 75, 90])
    x1090 = x[(x >= p10) & (x <= p90)]
    levels = discretize(x, bin_width=bin_width, bin_count=bin_count)
    p = np.bincount(levels)[1:] / n
    p = p[p > 0]
    return {
        "Energy": float(np.sum(x**2)),
        "TotalEnergy": float(np.sum(x**2) * voxel_volume),
        "Entropy": float(-np.sum(p * np.log2(p + EPS))),
        "Minimum": float(x.min()),
        "10Percentile": float(p10),
        "90Percentile": float(p90),
        "Maximum": float(x.max()),
        "Mean": float(mean),
        "Median": float(p50),
        "InterquartileRange": float(p75 - p25),
        "Range": float(x.max() - x.min()),
        "MeanAbsoluteDeviation": float(np.mean(np.abs(dev))),
        "RobustMeanAbsoluteDeviation": float(np.mean(np.abs(x1090 - x1090.mean()))),
        "RootMeanSquared": float(np.sqrt(np.mean(x**2))),
        "Variance": float(m2),
        "StandardDeviation": float(np.sqrt(m2)),
        "Skewness": float(m3 / m2**1.5) if m2 > 0 else 0.0,
        "Kurtosis": float(m4 / m2**2) if m2 > 0 else 0.0,
        "Uniformity": float(np.sum(p**2)),
    }


# ---------------------------------------------------------------------------
# Shape features
# ---------------------------------------------------------------------------
def mask_mesh(mask, spacing):
    """Triangle mesh of the ROI surface (marching cubes), in millimetres."""
    from skimage.measure import marching_cubes

    padded = np.pad(mask.astype(np.float32), 1)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=tuple(float(s) for s in spacing))
    return verts, faces


def mesh_area_volume(verts, faces):
    """Surface area (sum of triangle areas) and enclosed volume (divergence theorem)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1).sum()
    volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    return float(area), float(volume)


def shape_features(mask, spacing) -> dict:
    """Size and form of the ROI. Intensities are not used at all."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    spacing = np.asarray(spacing, dtype=float)
    n = int(mask.sum())
    voxel_volume = float(np.prod(spacing))
    verts, faces = mask_mesh(mask, spacing)
    area, volume = mesh_area_volume(verts, faces)

    hull = ConvexHull(verts)
    max_diameter = float(pdist(verts[hull.vertices]).max())

    coords = np.argwhere(mask) * spacing  # physical coordinates of voxel centres
    eig = np.sort(np.linalg.eigvalsh(np.cov(coords.T, bias=True)))[::-1]  # major >= minor >= least
    eig = np.clip(eig, 0, None)
    return {
        "VoxelVolume": n * voxel_volume,
        "MeshVolume": volume,
        "SurfaceArea": area,
        "SurfaceVolumeRatio": area / volume,
        "Sphericity": float((36 * np.pi * volume**2) ** (1 / 3) / area),
        "Maximum3DDiameter": max_diameter,
        "MajorAxisLength": float(4 * np.sqrt(eig[0])),
        "MinorAxisLength": float(4 * np.sqrt(eig[1])),
        "LeastAxisLength": float(4 * np.sqrt(eig[2])),
        "Elongation": float(np.sqrt(eig[1] / eig[0])),
        "Flatness": float(np.sqrt(eig[2] / eig[0])),
    }


# ---------------------------------------------------------------------------
# Neighbourhood directions
# ---------------------------------------------------------------------------
def directions(ndim: int):
    """Unique neighbour directions: 4 in 2D, 13 in 3D.

    Each pair of opposite directions (e.g. "right" and "left") is counted once,
    because a symmetric matrix already contains both.
    """
    out = []
    for d in itertools.product((-1, 0, 1), repeat=ndim):
        nz = [v for v in d if v != 0]
        if nz and nz[0] > 0:
            out.append(d)
    return out


def _shift(arr, offset, fill=0):
    """Return b with b[p] = arr[p - offset] (values outside the array -> fill)."""
    out = np.full_like(arr, fill)
    src, dst = [], []
    for o, n in zip(offset, arr.shape):
        if o >= 0:
            src.append(slice(0, n - o))
            dst.append(slice(o, n))
        else:
            src.append(slice(-o, n))
            dst.append(slice(0, n + o))
    out[tuple(dst)] = arr[tuple(src)]
    return out


# ---------------------------------------------------------------------------
# GLCM - gray level co-occurrence matrix
# ---------------------------------------------------------------------------
def glcm_matrices(levels, offsets=None, symmetric: bool = True, n_levels: int | None = None):
    """One co-occurrence matrix per direction.

    ``P[d, i-1, j-1]`` counts how often a voxel with gray level i has, at
    offset ``offsets[d]``, a neighbour with gray level j (both inside the ROI).
    """
    levels = np.asarray(levels)
    offsets = directions(levels.ndim) if offsets is None else offsets
    ng = int(levels.max()) if n_levels is None else n_levels
    mats = np.zeros((len(offsets), ng, ng))
    for k, off in enumerate(offsets):
        neighbour = _shift(levels, tuple(-o for o in off))  # neighbour[p] = levels[p + off]
        both = (levels > 0) & (neighbour > 0)
        i, j = levels[both] - 1, neighbour[both] - 1
        m = np.bincount(i * ng + j, minlength=ng * ng).reshape(ng, ng).astype(float)
        mats[k] = m + m.T if symmetric else m
    return mats


def glcm_features_from_matrix(P) -> dict:
    """Haralick-style features of ONE co-occurrence matrix (counts or probabilities)."""
    P = np.asarray(P, dtype=float)
    p = P / P.sum()
    ng = p.shape[0]
    i, j = np.meshgrid(np.arange(1, ng + 1), np.arange(1, ng + 1), indexing="ij")
    px, py = p.sum(1), p.sum(0)
    lv = np.arange(1, ng + 1)
    ux, uy = np.sum(px * lv), np.sum(py * lv)
    sx = np.sqrt(np.sum(px * (lv - ux) ** 2))
    sy = np.sqrt(np.sum(py * (lv - uy) ** 2))
    k_diff = np.abs(i - j)
    p_diff = np.bincount(k_diff.ravel(), weights=p.ravel(), minlength=ng)  # p_{x-y}(k), k = 0..Ng-1
    p_sum = np.bincount((i + j).ravel(), weights=p.ravel(), minlength=2 * ng + 1)[2:]  # k = 2..2Ng
    kd = np.arange(ng)
    diff_avg = np.sum(kd * p_diff)
    corr = 1.0 if sx * sy == 0 else (np.sum(p * i * j) - ux * uy) / (sx * sy)
    return {
        "Autocorrelation": float(np.sum(p * i * j)),
        "JointAverage": float(ux),
        "ClusterProminence": float(np.sum(p * (i + j - ux - uy) ** 4)),
        "ClusterShade": float(np.sum(p * (i + j - ux - uy) ** 3)),
        "ClusterTendency": float(np.sum(p * (i + j - ux - uy) ** 2)),
        "Contrast": float(np.sum(p * (i - j) ** 2)),
        "Correlation": float(corr),
        "DifferenceAverage": float(diff_avg),
        "DifferenceEntropy": float(-np.sum(p_diff * np.log2(p_diff + EPS))),
        "DifferenceVariance": float(np.sum(p_diff * (kd - diff_avg) ** 2)),
        "JointEnergy": float(np.sum(p**2)),
        "JointEntropy": float(-np.sum(p * np.log2(p + EPS))),
        "Id": float(np.sum(p / (1 + k_diff))),
        "Idm": float(np.sum(p / (1 + k_diff**2))),
        "InverseVariance": float(np.sum(p_diff[1:] / kd[1:] ** 2)),
        "MaximumProbability": float(p.max()),
        "SumEntropy": float(-np.sum(p_sum * np.log2(p_sum + EPS))),
    }


def _average(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def glcm_features(image, mask, bin_width=25.0, bin_count=None) -> dict:
    """GLCM features, averaged over all directions (PyRadiomics default)."""
    image, mask = crop_to_mask(image, mask)
    levels = discretize_image(image, mask, bin_width, bin_count)
    mats = glcm_matrices(levels)
    return _average([glcm_features_from_matrix(m) for m in mats if m.sum() > 0])


# ---------------------------------------------------------------------------
# GLRLM - gray level run length matrix
# ---------------------------------------------------------------------------
def glrlm_matrices(levels, offsets=None, n_levels: int | None = None):
    """``R[d, i-1, l-1]`` = number of runs of gray level i with length l along direction d.

    A *run* is a straight line of consecutive ROI voxels with the same gray level.
    Trick used here: the number of runs of length >= L equals the number of
    voxels that are exactly L-1 steps after the start of a run.
    """
    levels = np.asarray(levels)
    offsets = directions(levels.ndim) if offsets is None else offsets
    ng = int(levels.max()) if n_levels is None else n_levels
    max_len = max(levels.shape)
    out = np.zeros((len(offsets), ng, max_len))
    for k, off in enumerate(offsets):
        prev = _shift(levels, off)  # prev[p] = levels[p - off]
        same_as_prev = (levels > 0) & (levels == prev)
        current = (levels > 0) & ~same_as_prev  # run starts
        at_least = []  # at_least[L-1][g] = number of runs of level g with length >= L
        while current.any():
            at_least.append(np.bincount(levels[current], minlength=ng + 1)[1:])
            current = _shift(current, off, False) & same_as_prev
        at_least.append(np.zeros(ng))
        at_least = np.array(at_least).T  # (ng, L+1)
        out[k, :, : at_least.shape[1] - 1] = at_least[:, :-1] - at_least[:, 1:]
    last = np.nonzero(out.sum((0, 1)))[0]
    return out[:, :, : (last.max() + 1 if last.size else 1)]


def _size_features(P, n_voxels, prefix):
    """Shared formulas for GLRLM (runs) and GLSZM (zones).

    P[i-1, j-1]: number of runs/zones with gray level i and length/size j.
    """
    P = np.asarray(P, dtype=float)
    nr = P.sum()
    ng, nj = P.shape
    i = np.arange(1, ng + 1)[:, None]
    j = np.arange(1, nj + 1)[None, :]
    p = P / nr
    mu_i = np.sum(p * i)
    mu_j = np.sum(p * j)
    gln = np.sum(P.sum(1) ** 2) / nr
    sn = np.sum(P.sum(0) ** 2) / nr
    s = "Run" if prefix == "run" else "Zone"
    short = "ShortRun" if prefix == "run" else "SmallArea"
    long = "LongRun" if prefix == "run" else "LargeArea"
    size_n = "RunLengthNonUniformity" if prefix == "run" else "SizeZoneNonUniformity"
    return {
        f"{short}Emphasis": float(np.sum(P / j**2) / nr),
        f"{long}Emphasis": float(np.sum(P * j**2) / nr),
        "GrayLevelNonUniformity": float(gln),
        "GrayLevelNonUniformityNormalized": float(gln / nr),
        size_n: float(sn),
        f"{size_n}Normalized": float(sn / nr),
        f"{s}Percentage": float(nr / n_voxels),
        "GrayLevelVariance": float(np.sum(p * (i - mu_i) ** 2)),
        f"{s}Variance": float(np.sum(p * (j - mu_j) ** 2)),
        f"{s}Entropy": float(-np.sum(p * np.log2(p + EPS))),
        f"LowGrayLevel{s}Emphasis": float(np.sum(P / i**2) / nr),
        f"HighGrayLevel{s}Emphasis": float(np.sum(P * i**2) / nr),
    }


def glrlm_features_from_matrix(R, n_voxels) -> dict:
    return _size_features(R, n_voxels, "run")


def glrlm_features(image, mask, bin_width=25.0, bin_count=None) -> dict:
    """GLRLM features, averaged over all directions (PyRadiomics default)."""
    image, mask = crop_to_mask(image, mask)
    levels = discretize_image(image, mask, bin_width, bin_count)
    mats = glrlm_matrices(levels)
    n = int(mask.sum())
    return _average([glrlm_features_from_matrix(m, n) for m in mats if m.sum() > 0])


# ---------------------------------------------------------------------------
# GLSZM - gray level size zone matrix
# ---------------------------------------------------------------------------
def glszm_matrix(levels, n_levels: int | None = None):
    """``Z[i-1, s-1]`` = number of connected zones of gray level i with s voxels.

    Neighbours are all voxels touching a face, an edge or a corner
    (8-connectivity in 2D, 26-connectivity in 3D). No directions: a zone is
    the same whichever way you look at it.
    """
    levels = np.asarray(levels)
    ng = int(levels.max()) if n_levels is None else n_levels
    structure = np.ones((3,) * levels.ndim, dtype=bool)
    zones = []  # (gray level, size)
    for g in range(1, ng + 1):
        lab, n = ndi.label(levels == g, structure=structure)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            zones.extend((g, s) for s in sizes)
    max_size = max(s for _, s in zones)
    Z = np.zeros((ng, max_size))
    for g, s in zones:
        Z[g - 1, s - 1] += 1
    return Z


def glszm_features_from_matrix(Z, n_voxels) -> dict:
    return _size_features(Z, n_voxels, "zone")


def glszm_features(image, mask, bin_width=25.0, bin_count=None) -> dict:
    image, mask = crop_to_mask(image, mask)
    levels = discretize_image(image, mask, bin_width, bin_count)
    return glszm_features_from_matrix(glszm_matrix(levels), int(mask.sum()))


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
FAMILIES = ("shape", "firstorder", "glcm", "glrlm", "glszm")


def extract_features(image, mask, spacing, bin_width=25.0, bin_count=None, families=FAMILIES) -> dict:
    """Return one flat dictionary ``{"family_FeatureName": value}`` for one ROI."""
    image, mask = crop_to_mask(image, mask)
    voxel_volume = float(np.prod(spacing))
    out = {}
    if "shape" in families:
        out.update({f"shape_{k}": v for k, v in shape_features(mask, spacing).items()})
    if "firstorder" in families:
        fo = first_order_features(image, mask, voxel_volume, bin_width, bin_count)
        out.update({f"firstorder_{k}": v for k, v in fo.items()})
    if "glcm" in families:
        out.update({f"glcm_{k}": v for k, v in glcm_features(image, mask, bin_width, bin_count).items()})
    if "glrlm" in families:
        out.update({f"glrlm_{k}": v for k, v in glrlm_features(image, mask, bin_width, bin_count).items()})
    if "glszm" in families:
        out.update({f"glszm_{k}": v for k, v in glszm_features(image, mask, bin_width, bin_count).items()})
    return out


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------
def resample(image, mask, spacing, new_spacing=(2.0, 2.0, 2.0)):
    """Resample image (linear) and mask (nearest neighbour) to a new voxel size."""
    zoom = np.asarray(spacing, float) / np.asarray(new_spacing, float)
    img = ndi.zoom(image, zoom, order=1)
    msk = ndi.zoom(mask.astype(np.uint8), zoom, order=0).astype(bool)
    return img, msk, tuple(float(s) for s in new_spacing)


# ---------------------------------------------------------------------------
# Synthetic lesions for the modelling block and the homework
# ---------------------------------------------------------------------------
def _smooth_noise(rng, shape, sigma):
    f = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return f / (f.std() + 1e-9)


def make_lesion(rng, malignant: bool, scanner: str = "A", size: int = 40):
    """Simulate one liver lesion on a 1 mm isotropic grid.

    The rules are deliberately simple (and *invented* for teaching):
    malignant lesions tend to be larger, more irregular and more heterogeneous,
    with a darker necrotic core. Every property overlaps between the classes,
    so no single feature separates them perfectly.

    Scanner "A" mimics a smooth reconstruction kernel; scanner "B" mimics a
    sharp kernel with stronger, finer-grained noise.
    """
    c = (size - 1) / 2
    zz, yy, xx = np.mgrid[:size, :size, :size] - c
    r = np.sqrt(zz**2 + yy**2 + xx**2)

    radius = np.clip(rng.normal(8.6 if malignant else 7.5, 1.8), 4.0, 14.0)
    irregular = rng.uniform(0.08, 0.32) if malignant else rng.uniform(0.0, 0.20)
    surface_noise = _smooth_noise(rng, (size,) * 3, 4.0)
    mask = r < radius * (1 + irregular * surface_noise)
    lab, n = ndi.label(mask)
    if n > 1:
        mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    mask = ndi.binary_fill_holes(mask)

    liver = 55 + 6 * _smooth_noise(rng, (size,) * 3, 3.0)
    lesion_mean = rng.normal(36 if malignant else 31, 9)
    hetero = rng.uniform(5, 18) if malignant else rng.uniform(2, 11)
    lesion = lesion_mean + hetero * _smooth_noise(rng, (size,) * 3, 1.5)
    if malignant and rng.random() < 0.45:  # necrotic core
        lesion = lesion - rng.uniform(10, 25) * (r < 0.45 * radius)
    image = np.where(mask, lesion, liver)
    image = ndi.gaussian_filter(image, 0.8)  # partial volume blur at the edge

    if scanner == "A":
        noise = ndi.gaussian_filter(rng.standard_normal(image.shape), 0.9)
        noise *= 12 / noise.std()
    else:
        noise = 20 * rng.standard_normal(image.shape)
    image = image + noise
    return image.astype(np.float32), mask


def make_lesion_dataset(n_patients: int = 120, seed: int = 0, scanner_mix=("A",), malignant_rate=None):
    """Simulate a small radiomics study.

    Returns a list of dicts with keys ``image``, ``mask``, ``label`` (1 =
    malignant), ``patient_id`` and ``scanner``. Some patients have two lesions,
    which share the same label (a realistic source of data leakage).

    ``malignant_rate`` can be a dict ``{scanner: rate}`` to make the class
    balance depend on the scanner (a confounder).
    """
    rng = np.random.default_rng(seed)
    cases = []
    for pid in range(n_patients):
        scanner = scanner_mix[pid % len(scanner_mix)]
        rate = 0.5 if malignant_rate is None else malignant_rate[scanner]
        label = int(rng.random() < rate)
        n_lesions = 2 if rng.random() < 0.3 else 1
        for _ in range(n_lesions):
            image, mask = make_lesion(rng, bool(label), scanner)
            cases.append(
                {"image": image, "mask": mask, "label": label, "patient_id": f"P{pid:03d}", "scanner": scanner}
            )
    return cases


def save_lesions(path: str | Path, cases: list[dict], pad: int = 3):
    """Save a list of lesion dicts to a compressed ``.npz`` file.

    3D arrays are cropped to the bounding box of ``mask`` (plus ``pad`` voxels)
    to keep the file small; all other values are stored as per-case columns.
    """
    arrays, meta = {}, {}
    for i, case in enumerate(cases):
        sl = ndi.find_objects(case["mask"].astype(np.uint8))[0]
        sl = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
        for key, value in case.items():
            if isinstance(value, np.ndarray) and value.ndim == 3:
                arrays[f"{i:04d}/{key}"] = value[sl]
            else:
                meta.setdefault(key, []).append(value)
    arrays.update({f"meta/{k}": np.asarray(v) for k, v in meta.items()})
    np.savez_compressed(path, n_cases=len(cases), **arrays)


def load_lesions(path: str | Path) -> list[dict]:
    """Load lesions saved with :func:`save_lesions` as a list of dicts."""
    with np.load(path) as f:
        n = int(f["n_cases"])
        cases = [{} for _ in range(n)]
        for name in f.files:
            if name.startswith("meta/"):
                key = name[5:]
                for case, v in zip(cases, f[name].tolist()):
                    case[key] = v
            elif "/" in name:
                i, key = name.split("/", 1)
                cases[int(i)][key] = f[name]
    return cases
