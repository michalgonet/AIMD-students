"""Generate the fixed synthetic lesion datasets used in 09_homework.py.

Every student works on the same data, which is stored in the repository at
``data/radiomics/homework/``. Run this script only to regenerate it:

    uv run python notebooks/radiomics/make_homework_data.py
"""

from pathlib import Path

import numpy as np

import radiomics_utils as ru

SEED = 2026
OUT = Path(__file__).resolve().parent / ".." / ".." / "data" / "radiomics" / "homework"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Task 3: 40 lesions, each "scanned" on scanner A and on scanner B.
    # Two generators with the same seed draw the same lesion (and mask);
    # only the scanner noise, drawn last, differs.
    t3 = []
    for k in range(40):
        malignant = bool(k % 2)
        img_a, mask = ru.make_lesion(np.random.default_rng(SEED * 1000 + k), malignant, scanner="A")
        img_b, mask_b = ru.make_lesion(np.random.default_rng(SEED * 1000 + k), malignant, scanner="B")
        assert np.array_equal(mask, mask_b)
        t3.append({"image_A": img_a, "image_B": img_b, "mask": mask, "label": int(malignant), "lesion_id": f"L{k:02d}"})
    ru.save_lesions(OUT / "task3_two_scanners.npz", t3)

    # Task 4: two hospitals with different scanners and different malignancy rates.
    t4 = ru.make_lesion_dataset(
        n_patients=150, seed=SEED, scanner_mix=("A", "B"), malignant_rate={"A": 0.3, "B": 0.7}
    )
    ru.save_lesions(OUT / "task4_two_hospitals.npz", t4)

    for f in sorted(OUT.glob("*.npz")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
