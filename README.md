# AI in Medical Diagnosis | DICOM Lab

Learn to read DICOM files, work with CT intensities and patient coordinates, and align segmentations with their source
images. The lab uses interactive [marimo](https://marimo.io/) notebooks.

## Get started

Install uv. Then clone this repository and navigate to its directory:

```text
git clone https://github.com/michalgonet/AIMD-students.git
cd AIMD-students
```

Run the following commands to install the locked dependencies with Python 3.12 and open the first interactive notebook
in your browser:

```text
uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/01_dicom_introduction.py
```

Both commands work in Windows PowerShell, macOS and Linux. To browse the other notebooks, run
`uv run --locked marimo edit notebooks/`.

## Work through the lab

Start by running the environment check in the first notebook. For each section, read the explanation, make a prediction,
then use the controls or run the code to see what happens. Complete the `TODO` cells in the exercises and write a short
response to each review question. Use an attribute, measurement or visual comparison to support your reasoning.

| Notebook                                                                           | Topic                                                                     |
|------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| [01 Introduction](notebooks/01_dicom_introduction.py)                              | DICOM objects, identifiers and image types                                |
| [02 File structure](notebooks/02_dicom_file_structure.py)                          | File Meta, transfer syntax, tags and sequences                            |
| [03 Pixel data and HU](notebooks/03_pixel_data_and_hu.py)                          | Decoding, intensity conversion and display polarity                       |
| [04 CT windowing](notebooks/04_ct_windowing.py)                                    | Centre, width and windowed model inputs                                   |
| [05 Volume geometry and MPR](notebooks/05_volume_geometry_and_mpr.py)              | Slice order, patient coordinates and reconstructed views                  |
| [05b Advanced geometry](notebooks/05b_advanced_geometry.py)                        | Orientation, scouts, affines and multiframe metadata (optional extension) |
| [06 Metadata and de-identification](notebooks/06_metadata_and_deidentification.py) | Dataset inventory, patient-level splitting and cleaning teaching files    |
| [07 Segmentation and NIfTI](notebooks/07_segmentation_and_nifti.py)                | DICOM SEG, mask measurement and spatial alignment                         |
| [08 Capstone](notebooks/08_capstone.py)                                            | Build, inspect and verify a CT volume from a mixed folder                 |

Keep `data/` next to `notebooks/`. The notebooks use the supplied teaching data and write generated files to `outputs/`.
Keep your conclusions alongside your code, including the units and the checks you ran.

## Teaching data sources

- Chest PET/CT examples from the [ACRIN-NSCLC-FDG-PET collection](https://doi.org/10.7937/tcia.2019.30ilqfcl)
  via [OHIF viewer-testdata](https://github.com/OHIF/viewer-testdata).
- Whole-body capstone examples from the Juno collection
  in [OHIF viewer-testdata](https://github.com/OHIF/viewer-testdata), with liver and other masks generated using
  TotalSegmentator.
  See [OHIF's data citations and licensing notes](https://github.com/OHIF/viewer-testdata/blob/master/datacitation.md).
- Tilted head CT and reconstruction-kernel phantom examples from [dcm_qa_ct](https://github.com/neurolabusc/dcm_qa_ct).
- Single-file examples from [pydicom-data](https://github.com/pydicom/pydicom-data)
  and [pydicom](https://github.com/pydicom/pydicom).
- The example files in `data/dirty/` have fictional identifiers and annotations added for the de-identification
  exercise.

ACRIN source citation: Kinahan P., Muzi M., Bialecki B., Herman B., and Coombs L. (2019). *Data from the ACRIN 6668
Trial NSCLC-FDG-PET* (Version 2). The Cancer Imaging Archive. [DOI](https://doi.org/10.7937/tcia.2019.30ilqfcl)
