# Diffusion on handwritten digits

A CPU experiment on the scikit-learn 8×8 digits dataset. The notebook compares targeted FGSM with classifier-guided DDIM edits and evaluates plain purification, guided purification, and direct noisy classification. It uses the supplied pretrained weights embedded in the notebook.

## Files for review

- [Executed project notebook](Project_Diffusion_Adversarial_Examples.ipynb) contains the implementations, sweeps, plots, two holdout tables, the optional FGSM defense experiment, blind human audit, and discussion.
- [Figures](figures/) contains all 11 notebook plots as standalone PNG files, plus a preview of the interactive viewer.
- [Results](results/) contains the development sweeps, both holdout tables, the FGSM defense tables, and the 24 audit readings with the corresponding original and predicted digits.
- [Offline viewer](Diffusion_on_Digits.html) compares original, edited, and purified digits. Download the HTML file and open it in a browser.

## Results

The fixed holdout contained 240 digits. Guided diffusion produced 131 proxy joint successes, compared with 124 for FGSM. A joint success requires the victim to predict the fixed wrong target while the independent SVM retains the original digit label. On those 131 guided-diffusion cases, plain purification recovered 67 original labels, guided purification recovered 89, and direct noisy classification recovered 96.

As the optional extra experiment, the same frozen defense was applied to the FGSM holdout attack. On FGSM's 124 joint successes, plain purification recovered 73 original labels, guided purification recovered 88, and direct noisy classification recovered 99. Over all 240 attacked images, however, every defense was less accurate on FGSM than on guided diffusion.

The blind human audit preserved 15 of 24 original labels and identified 10 joint successes. The SVM preserved 19 labels and identified 12 joint successes on the same images. Three human readings were ambiguous. To repeat the audit blind, open the [unlabeled grid](figures/10-blind-audit-grid.png) before looking at the audit CSV or the viewer's digit comparisons.

![Development diffusion sweep](figures/07-diffusion-development-sweep.png)

## Reproduce the run

Open the notebook in a Colab CPU runtime and run the cells in order. The supplied notebook already includes the human audit labels and frozen settings. The development split has 200 eligible digits. The final attack settings are diffusion start 15 and guidance weight 8, with FGSM strength 0.3 as the closest tested pixel-RMSE match. The final purification settings are start 30 and guidance weight 4.

For a local run with Python 3.12, `pip install -r requirements.txt` installs the recorded numerical package versions and JupyterLab. Launch it with `jupyter lab` and run the notebook from top to bottom. The HTML viewer contains a snapshot of the saved results.

Run `python3 scripts/export_review_artifacts.py` to check or regenerate the standalone PNG and CSV exports from the checked-in notebook and viewer. The table CSVs use the notebook's displayed rounding.
