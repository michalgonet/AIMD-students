import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="R9 · Homework")


@app.cell
def _():
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi

    sys.path.insert(0, str(mo.notebook_dir()))
    import radiomics_utils as ru

    DATA = (mo.notebook_dir() / ".." / ".." / "data").resolve()
    return DATA, mo, pd, ru


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lab 2 · Homework — A small radiomics study, done properly

    In this homework you go through the whole radiomics pipeline on your own, in the same order as in the lab. The four tasks build on each other:

    1. **Task 1** — you extract features from the real organs of our CT scan and check whether they reflect anatomy: organs that look alike should get similar feature values.
    2. **Task 2** — you check how much the feature values depend on *your own choices* of settings (bin width and voxel size), as in Blocks 4 and 6.
    3. **Task 3** — you check how much the feature values depend on the *reader* who draws the mask and on the *scanner*, using simulated lesions, as in Block 6. The result is a list of robust features.
    4. **Task 4** — you build a prediction model on data from two hospitals with two different scanners, as in Block 7. Here you meet a new problem: the scanner is a **confounder**. This term is explained in Task 4. You will use the robust features from Task 3 here.

    All the code you need has already appeared in the earlier blocks of the lab. Whenever you are stuck, go back to the block mentioned in the task and reuse its code.

    ### Rules

    * **Data.** All students work on the same data, stored in the repository: the CT scan with organ masks (`data/radiomics/`) and two sets of simulated liver lesions (`data/radiomics/homework/`). The cell below loads the lesions; Task 1 loads the CT.
    * **Code.** Complete every cell marked `TODO`. Each task ends with a few **result variables** that start with the value `None` and that you have to fill in, for example `most_similar_organs`. Before you submit, check that none of them is still `None`.
    * **Answers.** Every task ends with **questions**. Write your answers in the markdown cell under the task, in full sentences. Support every answer with evidence from your own results: a number, a table or a plot. An answer without evidence gets no points, even if it is correct.
    * **Readability.** Add a short comment wherever a step of your code is not obvious.
    * **What to submit.** Submit two files: this notebook (`09_homework.py`) and an HTML export of it that shows all outputs. You create the export with this command, run from the main folder of the repository:
      `uv run --locked marimo export html notebooks/radiomics/09_homework.py -o outputs/homework_<your_index>.html`
    * The deadline and the way to submit will be announced by your instructor.

    | Task | Topic | Points |
    |---|---|---|
    | 1 | Radiomic profile of organs | 10 |
    | 2 | Sensitivity to preprocessing settings | 10 |
    | 3 | Robustness to segmentation and scanner | 10 |
    | 4 | A multi-scanner prediction model | 20 |
    | | **Total** | **50** |
    """)
    return


@app.cell
def _(DATA, ru):
    # The simulated lesions used in Tasks 3 and 4 (the same for every student).
    # Each lesion is a dict; images and masks are small 3D arrays on 1 mm voxels.
    t3_lesions = ru.load_lesions(DATA / "radiomics" / "homework" / "task3_two_scanners.npz")
    hw_cases = ru.load_lesions(DATA / "radiomics" / "homework" / "task4_two_hospitals.npz")

    {
        "Task 3 lesions": len(t3_lesions),
        "Task 3 keys": sorted(t3_lesions[0]),
        "Task 4 lesions": len(hw_cases),
        "Task 4 patients": len({c["patient_id"] for c in hw_cases}),
        "Task 4 keys": sorted(hw_cases[0]),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 1 — Radiomic profile of organs (10 points)

    **The question of this task.** If radiomic features really describe what tissue looks like, then organs that look alike should have similar feature values, and organs that look very different should have very different values. For example, the five lung lobes should resemble each other, and the left kidney should resemble the right kidney. Here you check whether this holds. This is a basic sanity check that every radiomics pipeline should pass before it is used on patients.

    **What to do, step by step.**

    1. **Extract the features.** The first code cell already loads the CT and the 11 organ masks with `ru.load_case`. For each organ, compute all features with `ru.extract_features(ct, mask, spacing, bin_width=25)`, which gives one dictionary of about 70 numbers per organ. Collect the results in a pandas DataFrame called `organ_features`, with one row per organ and one column per feature. (Section 2.8 builds a similar table for the first-order features only.)
    2. **Put all features on the same scale.** The features are measured in completely different units. The volume of the liver is more than a million mm³, while sphericity lies between 0 and 1. If we compared the organs on the raw numbers, the large-valued features would decide everything. We therefore **standardise** each feature, which is also called computing a *z-score*: for every column, subtract the mean of that column over the 11 organs and divide by its standard deviation over the 11 organs. After this step, every feature has a mean of 0 and a standard deviation of 1, and a value of +2 means "two standard deviations above the average organ". A feature with the same value in all organs has a standard deviation of 0 and cannot be divided by it, so remove such features before standardising.
    3. **Show the result as a heatmap.** Plot the standardised table as an image with the organs on one axis and the features on the other (for example with `plt.imshow` or `ax.pcolormesh`). Use a *diverging* colour map such as `"RdBu_r"`, with the colour limits symmetric around 0 (for example from −3 to 3), so that values above the average and below the average get opposite colours. Label both axes with the organ and feature names.
    4. **Measure how different every pair of organs is.** Treat each organ as a point in a space with one axis per feature. The *Euclidean distance* between two points is the usual straight-line distance, so it is small when two organs have similar values for most features. Compute it for all pairs with `scipy.spatial.distance.pdist`, and turn the result into an 11 × 11 table with `scipy.spatial.distance.squareform`. Then find the pair of different organs with the smallest distance and the pair with the largest distance, and store them as `most_similar_organs` and `most_different_organs`, each as a tuple of two organ names, for example `("liver", "spleen")`.

    **Questions.**

    (a) Which pair of organs is the most similar? Is this what you would expect from anatomy? Explain why.

    (b) In the heatmap, find two features that clearly separate the lung lobes from all the solid organs. Explain *why* these two features behave like this, using what you learned about first-order features (Block 2) and texture features (Blocks 4–5).

    (c) The distance in step 4 gives every feature the same weight. In Block 7 we saw, however, that many features are strongly correlated with each other, so that they carry almost the same information several times. How could this distort the distance between organs? Suggest one way to improve the comparison.
    """)
    return


@app.cell
def _(DATA, pd, ru):
    ct, spacing, masks = ru.load_case(DATA / "radiomics")

    # TODO 1.1: organ_features = DataFrame with one row per organ.
    organ_features = pd.DataFrame()
    return


@app.cell
def _():
    # TODO 1.2: z-score each feature across organs (drop constant features).
    # TODO 1.3: heatmap.
    # TODO 1.4: pairwise distances.
    most_similar_organs = None  # e.g. ("organ_a", "organ_b")
    most_different_organs = None
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Answers to Task 1** (edit this cell):

    (a) ...

    (b) ...

    (c) ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 2 — Sensitivity to preprocessing settings (10 points)

    **The question of this task.** In Block 4 you saw that the bin width changes the texture features, and in Block 6 you saw that the voxel size changes them too. Neither of these is a property of the patient; both are choices made by the person who runs the analysis. Here you measure, for every feature, how much its value moves when only these choices change and the patient stays the same. A feature that moves a lot can only be compared between studies that used exactly the same settings.

    You work with the five solid organs: **liver, spleen, kidney_left, kidney_right and heart**.

    **What to do, step by step.**

    1. **Compute the features under six settings.** Combine three bin widths (10, 25 and 50 HU) with two voxel sizes: the original voxel size of the scan, and voxels resampled to 2 × 2 × 2 mm. That gives 3 × 2 = 6 settings. For each of the five organs and each of the six settings, compute all features with `ru.extract_features`, so you get 5 × 6 = 30 feature dictionaries. For the resampled version use `ru.resample(image, mask, spacing, (2.0, 2.0, 2.0))`, which returns the new image, the new mask and the new spacing (Section 6.2). Resampling the whole CT is slow, so first cut out a small box around the organ with `ru.crop_to_mask(ct, mask, pad=2)` and resample only that box.
    2. **Measure how much each feature moves.** For one feature and one organ you now have six values, one per setting. We summarise how much they differ with the **coefficient of variation** (CV): the standard deviation of the six values divided by the absolute value of their mean, $CV = \sigma / \lvert\mu\rvert$. Dividing by the mean makes the result independent of the units, so features of very different sizes can be compared. A CV of 0.05 means that the values typically differ by about 5 % from their average; a CV of 1 means they differ by about as much as the value itself. Compute the CV for every feature and every organ, and then average it over the five organs, which gives one number per feature.
    3. **Leave out the shape features.** Shape features are computed from the mask alone and never look at the gray levels, so the bin width cannot change them. Leave them out of the CV analysis. In answer (a), say which of the two settings *can* still change them.
    4. **Plot the result.** Draw the average CV of every feature as a bar chart, sorted from the most stable feature to the least stable one. Colour each bar by the feature family (the part of the name before the first underscore, for example `glcm`). Use a logarithmic y-axis (`ax.set_yscale("log")`), because the CV values span several orders of magnitude.
    5. **Store the result.** Set `most_stable_features` to the names of the 5 features with the smallest average CV, and `least_stable_features` to the names of the 5 features with the largest average CV, both as lists.

    **Questions.**

    (a) Which feature families are the most sensitive to the settings? Choose one of the least stable features and explain the mechanism: why does exactly this feature change when the bin width or the voxel size changes? Also say which setting can change the shape features, and why.

    (b) A colleague computed GLCM contrast with a bin width of 25 HU on images with 1 mm voxels. They want to compare their value with a published value that was computed with a bin width of 10 HU on images with 2 mm voxels. What do you tell them, and why?

    (c) The CV divides by the mean. Why is the CV a poor measure of stability for a feature whose mean is close to zero? Give an example of such a feature from your own results.
    """)
    return


@app.cell
def _():
    # TODO 2.1: features for 5 organs x 3 bin widths x 2 voxel sizes.
    settings_features = None
    return


@app.cell
def _():
    # TODO 2.2-2.5: CV per feature (without shape features), sorted bar chart, result lists.
    most_stable_features = None  # list of 5 feature names
    least_stable_features = None  # list of 5 feature names
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Answers to Task 2** (edit this cell):

    (a) ...

    (b) ...

    (c) ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 3 — Robustness to segmentation and scanner (10 points)

    **The question of this task.** Task 2 looked at the settings, which we can fix and report. Two other sources of variability are much harder to control: the **reader**, who draws the mask slightly differently each time, and the **scanner**, which adds its own noise and sharpness. Here you measure, for every feature, how robust it is against each of the two, on the simulated lesions. The features that survive both tests are the ones we can trust in a study that uses data from several hospitals, and you will use them again in Task 4. The reader part repeats Sections 6.3–6.4 of Block 6, so most of the code can be copied from there. The scanner part is new, but it uses the same ICC function.

    **What to do, step by step.**

    1. **The data: 40 lesions, each on both scanners.** Use `t3_lesions`, loaded at the top of the notebook. It is a list of 40 dictionaries, one per lesion, with the keys `image_A`, `image_B`, `mask`, `label` (1 = malignant) and `lesion_id`. Every lesion was simulated twice with `ru.make_lesion`: once on scanner A and once on scanner B, from the same random seed. `ru.make_lesion` first draws the lesion itself (its size, shape, density and necrosis) and only at the very end draws the noise of the scanner, so both images show exactly the same lesion with the same `mask`, and only the noise differs. Scanner A adds mild noise that is smooth from voxel to voxel, imitating a soft reconstruction kernel; scanner B adds stronger noise that is independent from voxel to voxel, imitating a sharp kernel. This is the same patient scanned on two machines, something that is almost impossible to obtain with real patients. Every second lesion is malignant, so there are 20 benign and 20 malignant lesions.
    2. **Robustness to the reader.** Use only the scanner A images. As in Section 6.3, simulate three readers for every lesion: a mask that is one voxel too small (`ndi.binary_erosion(mask)`), the exact mask, and a mask that is one voxel too large (`ndi.binary_dilation(mask)`). Compute all features for each of the three masks with `ru.extract_features(image, reader_mask, (1.0, 1.0, 1.0), bin_width=10)`. Then, for each feature, build a table with 40 rows (the lesions) and 3 columns (the readers) and compute its ICC with `icc_2_1`. Copy the function `icc_2_1` from Section 6.4 into the code cell below, replacing the placeholder. Store the results in a pandas Series `seg_icc` with the feature names as the index.
    3. **Robustness to the scanner.** Now keep the exact mask and change the scanner. Compute all features once on the scanner A image and once on the scanner B image of each lesion. For each feature, build a table with 40 rows and 2 columns (scanner A and scanner B), compute its ICC, and store the results in a pandas Series `scanner_icc`.
    4. **Show both results in one plot.** Make a scatter plot with one point per feature: the x position is its ICC for the readers (`seg_icc`) and the y position is its ICC for the scanners (`scanner_icc`). Colour the points by feature family. Draw a dashed vertical line and a dashed horizontal line at an ICC of 0.75, the usual threshold for "good" reliability (Section 6.4). The two lines split the plot into four quadrants. The top-right quadrant contains the features that are robust to both sources. Write the feature names next to the points in that quadrant.
    5. **Store the robust features.** Set `robust_features` to the list of names of the features whose ICC is above 0.75 in **both** analyses.

    **Questions.**

    (a) Which feature families end up in the top-right quadrant? Which families are robust to one source of variability but not to the other? For each such case, explain the reason, using what you learned in Block 6 about the partial-volume rim at the border of a lesion and about noise.

    (b) Is a robust feature automatically a *useful* feature for predicting malignancy? Check it on your own lesions: pick two features from `robust_features` and compute the AUC of each one alone for separating benign from malignant lesions (Section 7.2, `roc_auc_score(labels, feature_values)`).

    (c) Our simulated readers differ from each other in a very regular way: the mask grows or shrinks by exactly one voxel everywhere on its border. Real readers do not disagree like that. Describe how real readers differ, and suggest a more realistic way to simulate this.
    """)
    return


@app.cell
def _():
    def icc_2_1(Y):
        """TODO: copy from Block 6."""
        raise NotImplementedError

    # TODO 3.1-3.3: segmentation ICC and scanner ICC for each feature.
    seg_icc = None  # e.g. a pandas Series: feature -> ICC
    scanner_icc = None
    return


@app.cell
def _():
    # TODO 3.4-3.5: scatter plot and robust features.
    robust_features = None  # list of feature names
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Answers to Task 3** (edit this cell):

    (a) ...

    (b) ...

    (c) ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Task 4 — A multi-scanner prediction model (20 points)

    **The situation.** Two hospitals decide to pool their data to build a model that predicts whether a liver lesion is malignant.

    * **Hospital A** uses scanner A, which has a smooth reconstruction kernel. It is a *screening centre*: it examines many people without symptoms, so only about **30 %** of its lesions are malignant.
    * **Hospital B** uses scanner B, which has a sharp kernel with more noise. It is a *cancer centre*: patients are sent there because cancer is already suspected, so about **70 %** of its lesions are malignant.

    The lesions themselves are biologically the same in both hospitals; a malignant lesion looks the same whichever hospital it comes from. Only two things differ: the scanner and the proportion of malignant lesions. This dataset is `hw_cases`, loaded at the top of the notebook: a list of 197 lesions from 150 patients, each a dictionary with the keys `image`, `mask`, `label` (1 = malignant), `patient_id` and `scanner`.

    **What a confounder is.** In this dataset, "scanned on scanner B" and "malignant" occur together much more often than chance would predict, even though the scanner does not cause cancer. A variable that is linked both to the outcome and to the data in this way is called a **confounder**. It is dangerous because a model can get good results by recognising the confounder instead of the disease. Here, a model can learn "sharp noise, so probably hospital B, so probably malignant". Such a model looks good on this dataset but fails in any hospital where the proportions are different. In this task you build such a model on purpose, measure how much of its performance comes from the confounder, and try two ways of removing it.

    **What to do, step by step.**

    1. **Build the feature table.** For every lesion in `hw_cases`, compute all features with `ru.extract_features(case["image"], case["mask"], (1.0, 1.0, 1.0), bin_width=10)`; the lesions are simulated on 1 mm voxels. Collect them in a DataFrame `hw_table` with one row per lesion, containing the columns `patient_id`, `scanner` and `label` (1 for malignant, 0 for benign), followed by all the feature columns.
    2. **The naive model: all lesions together.** This is what most people would do first. Build the same pipeline as in Block 7: `make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))`. Evaluate it with 5-fold cross-validation, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, with `groups=hw_table["patient_id"]`, so that both lesions of a patient always end up in the same fold (Section 7.4). Use `cross_val_predict(..., method="predict_proba")[:, 1]` to get **out-of-fold** probabilities: each lesion receives the prediction of the model that did *not* see it during training, so the predictions are honest (Section 7.6). Then compute three AUC values from these same predictions:
        * the **pooled AUC**, over all lesions of both hospitals;
        * the AUC over the lesions of **scanner A only**;
        * the AUC over the lesions of **scanner B only**.

        The last two tell you how well the model separates benign from malignant lesions *within* one hospital, where the scanner cannot help it.
    3. **Measure how strong the confounder is.** Answer two questions with numbers.
        * (i) How well does the scanner alone predict malignancy? Use the variable "the lesion was scanned on scanner B" (1 or 0) as if it were a prediction, and compute its AUC against the labels. It contains no information about the lesion at all.
        * (ii) How easily can the features reveal the scanner? Repeat the cross-validation of step 2 with exactly the same pipeline and folds, but with the **scanner** as the target instead of the malignancy label (for example `y = (hw_table["scanner"] == "B")`). Report the AUC.
    4. **First remedy: harmonisation.** One common way to remove scanner differences is to standardise every feature *separately within each scanner*. For the lesions of scanner A, subtract the mean of scanner A's lesions and divide by their standard deviation. Do the same for scanner B with scanner B's own mean and standard deviation. After this, every feature has a mean of 0 and a standard deviation of 1 in each hospital, so a simple shift in values caused by the scanner disappears. The pandas command `hw_table.groupby("scanner")[feature_columns].transform(lambda col: (col - col.mean()) / col.std())` does exactly this. Then repeat step 2 on the harmonised features and compute the same three AUC values.
    5. **Second remedy: only robust features.** Go back to the original, un-harmonised features and keep only the columns listed in `robust_features` from Task 3, the features that barely change between the scanners. Repeat step 2 and compute the three AUC values.
    6. **Summarise.** Collect the results of steps 2, 4 and 5 in one DataFrame `auc_table`, with one row per model (naive, harmonised, robust features only) and three columns (pooled AUC, AUC within scanner A, AUC within scanner B). Then fill in the result variables in the code cell of this task.

    **Questions.**

    (a) The naive pooled AUC is higher than both AUC values computed within one hospital. How can a model be better on all lesions together than on each hospital separately? Which part of the pooled AUC reflects a real ability to recognise malignant lesions, and which part comes from the confounder?

    (b) What does the result of step 3 (ii) tell you about how easily a model can recognise which scanner an image comes from? Relate your answer to what you learned in Block 6 about the reconstruction kernel.

    (c) After harmonisation the pooled AUC goes down. Is this a good sign or a bad sign? Which numbers in your table best describe how useful the model would be for a doctor, and why?

    (d) **A trap of harmonisation.** Standardising within each hospital also removes a *real* difference between the hospitals: hospital B really has more malignant lesions (70 % against 30 %), so its lesions really are larger and more heterogeneous on average. Explain why standardising within each hospital erases this difference too. Then explain why this would be a problem if you trained a model in hospital A and used it in hospital B. (Optional, +2 points: demonstrate it. Train the model on the hospital A lesions only and test it on the hospital B lesions, once with and once without harmonisation, and compare the accuracy, the sensitivity and the specificity.)

    (e) A third hospital, with a scanner you do not know, wants to use your model. Which of your models would you give them, and what would you do before the model is used on their patients?
    """)
    return


@app.cell
def _(pd):
    # TODO 4.1: feature table.
    hw_table = pd.DataFrame()  # columns: patient_id, scanner, label + features
    return


@app.cell
def _():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # TODO 4.2-4.6
    auc_all_features_pooled = None  # cross-validated AUC, both scanners together
    auc_within_scanner_A = None  # same out-of-fold predictions, scanner A lesions only
    auc_within_scanner_B = None  # same out-of-fold predictions, scanner B lesions only
    auc_scanner_only = None  # "scanner is B" as the only predictor of malignancy
    auc_predict_scanner = None  # cross-validated AUC for predicting the scanner from the features
    auc_harmonised_pooled = None
    auc_robust_features_pooled = None
    auc_table = None  # DataFrame summarising all model variants
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Answers to Task 4** (edit this cell):

    (a) ...

    (b) ...

    (c) ...

    (d) ...

    (e) ...
    """)
    return


if __name__ == "__main__":
    app.run()
