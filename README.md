# AI in Medical Diagnosis | Labs

This repository contains two labs built from interactive [marimo](https://marimo.io/) notebooks:

* **Lab 1 — DICOM** (`notebooks/dicoms/`): read DICOM files, work with CT intensities and patient coordinates, and align segmentations with their source images.
* **Lab 2 — Radiomics** (`notebooks/radiomics/`): turn images into quantitative features and use them to build a prediction model.

## Get started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone this repository and go to its folder:
   ```text
   git clone https://github.com/michalgonet/AIMD-students.git
   cd AIMD-students
   ```
3. Install the locked dependencies with Python 3.12:
   ```text
   uv sync --locked --python 3.12
   ```
4. Open the lab you need in your browser:

   | Lab | Command |
   |---|---|
   | Lab 1 — DICOM | `uv run --locked marimo edit notebooks/dicoms/01_dicom_introduction.py` |
   | Lab 2 — Radiomics | `uv run --locked marimo edit notebooks/radiomics/01_what_is_radiomics.py` |

All commands work in Windows PowerShell, macOS and Linux and must be run from the main folder of the repository (the one with this README and `pyproject.toml`). To see all notebooks of a lab in the marimo file browser, open the folder instead of a file, for example `uv run --locked marimo edit notebooks/radiomics/`.

**Already cloned the repository for Lab 1?** Lab 2 adds new data and two new packages (scikit-image and scikit-learn). Update your copy and reinstall the dependencies before opening it:
```text
git pull
uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/radiomics/01_what_is_radiomics.py
```
The Lab 1 notebooks have moved from `notebooks/` to `notebooks/dicoms/`. If `git pull` stops because you changed Lab 1 notebooks locally, copy your edited files somewhere outside the repository, run `git stash`, then `git pull` again.

The first notebook of each lab starts with an environment check; if it shows a missing package, run `uv sync --locked --python 3.12` again.

## Lab 1 — DICOM

Start by running the environment check in the first notebook. For each section, read the explanation, make a prediction, then use the controls or run the code to see what happens. Complete the `TODO` cells in the exercises and write a short response to each review question. Use an attribute, measurement or visual comparison to support your reasoning.

| Notebook | Topic |
|---|---|
| [01 Introduction](notebooks/dicoms/01_dicom_introduction.py) | DICOM objects, identifiers and image types |
| [02 File structure](notebooks/dicoms/02_dicom_file_structure.py) | File Meta, transfer syntax, tags and sequences |
| [03 Pixel data and HU](notebooks/dicoms/03_pixel_data_and_hu.py) | Decoding, intensity conversion and display polarity |
| [04 CT windowing](notebooks/dicoms/04_ct_windowing.py) | Centre, width and windowed model inputs |
| [05 Volume geometry and MPR](notebooks/dicoms/05_volume_geometry_and_mpr.py) | Slice order, patient coordinates and reconstructed views |
| [05b Advanced geometry](notebooks/dicoms/05b_advanced_geometry.py) | Orientation, scouts, affines and multiframe metadata (optional extension) |
| [06 Metadata and de-identification](notebooks/dicoms/06_metadata_and_deidentification.py) | Dataset inventory, patient-level splitting and cleaning teaching files |
| [07 Segmentation and NIfTI](notebooks/dicoms/07_segmentation_and_nifti.py) | DICOM SEG, mask measurement and spatial alignment |
| [08 Capstone](notebooks/dicoms/08_capstone.py) | Build, inspect and verify a CT volume from a mixed folder |

## Lab 2 — Radiomics

The second lab (about 4 hours) turns images into quantitative features and uses them to build a prediction model. Blocks R1–R8 are a guided demonstration presented in class: open them, run them and follow the explanations; you do not need to write code there. All the hands-on work is in the homework (R9). Open the lab with:

```text
uv run --locked marimo edit notebooks/radiomics/01_what_is_radiomics.py
```

To open the homework directly, and to export it to HTML for submission:

```text
uv run --locked marimo edit notebooks/radiomics/09_homework.py
uv run --locked marimo export html notebooks/radiomics/09_homework.py -o outputs/homework_<your_index>.html
```

| Notebook | Topic |
|---|---|
| [R1 What is radiomics?](notebooks/radiomics/01_what_is_radiomics.py) | The radiomics pipeline, feature families, today's CT and organ masks |
| [R2 First-order features](notebooks/radiomics/02_first_order_features.py) | Histogram statistics, robustness to outliers, entropy and binning |
| [R3 Shape features](notebooks/radiomics/03_shape_features.py) | Volume, surface mesh, sphericity, diameters, elongation and flatness |
| [R4 Discretisation and GLCM](notebooks/radiomics/04_discretisation_and_glcm.py) | Gray-level binning, co-occurrence matrices by hand and on organs |
| [R5 GLRLM and GLSZM](notebooks/radiomics/05_glrlm_and_glszm.py) | Run-length and size-zone matrices, fine versus coarse texture |
| [R6 Preprocessing and robustness](notebooks/radiomics/06_preprocessing_and_robustness.py) | Reconstruction kernel, resampling, segmentation variability, ICC, LoG filters |
| [R7 From features to a model](notebooks/radiomics/07_radiomics_modelling.py) | AUC, redundancy, cross-validation, data leakage, external validation |
| [R8 Habitat imaging](notebooks/radiomics/08_habitats.py) | Tumour subregions from several images, k-means clustering, habitat features and their pitfalls |
| [R9 Homework](notebooks/radiomics/09_homework.py) | A small multi-scanner radiomics study |

The feature formulas are implemented step by step in the notebooks and collected in [`radiomics_utils.py`](notebooks/radiomics/radiomics_utils.py). They follow the PyRadiomics / IBSI definitions; PyRadiomics itself is not required.

Keep `data/` next to `notebooks/`. The notebooks use the supplied teaching data and write generated files to `outputs/`. Keep your conclusions alongside your code, including the units and the checks you ran.

## Teaching data sources

- Chest PET/CT examples from the [ACRIN-NSCLC-FDG-PET collection](https://doi.org/10.7937/tcia.2019.30ilqfcl) via [OHIF viewer-testdata](https://github.com/OHIF/viewer-testdata).
- Whole-body capstone examples from the Juno collection in [OHIF viewer-testdata](https://github.com/OHIF/viewer-testdata), with liver and other masks generated using TotalSegmentator. See [OHIF's data citations and licensing notes](https://github.com/OHIF/viewer-testdata/blob/master/datacitation.md).
- Tilted head CT and reconstruction-kernel phantom examples from [dcm_qa_ct](https://github.com/neurolabusc/dcm_qa_ct).
- Single-file examples from [pydicom-data](https://github.com/pydicom/pydicom-data) and [pydicom](https://github.com/pydicom/pydicom).
- `data/radiomics/` contains the axial CT of the Juno capstone series converted to NIfTI and cropped to the chest and upper abdomen, with the matching TotalSegmentator organ masks resampled onto the same grid.
- The lesions used in Lab 2, Blocks 6–9, are simulated by `radiomics_utils.make_lesion` and do not come from patients.
- The example files in `data/dirty/` have fictional identifiers and annotations added for the de-identification exercise.

ACRIN source citation: Kinahan P., Muzi M., Bialecki B., Herman B., and Coombs L. (2019). *Data from the ACRIN 6668 Trial NSCLC-FDG-PET* (Version 2). The Cancer Imaging Archive. [DOI](https://doi.org/10.7937/tcia.2019.30ilqfcl)
