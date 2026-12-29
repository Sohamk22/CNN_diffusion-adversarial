# Natural-Looking Adversarial Digits with Diffusion

Can a diffusion model edit a handwritten digit so a classifier predicts the wrong digit while a person still recognizes the original? This CPU project compares classifier-guided DDIM edits with targeted FGSM on 8×8 digits, then tests three defenses.

[Executed notebook](Project_Diffusion_Adversarial_Examples.ipynb) · [Open in Colab](https://colab.research.google.com/github/Sohamk22/CNN_diffusion-adversarial/blob/main/Project_Diffusion_Adversarial_Examples.ipynb) · [Figures](figures/) · [Results CSVs](results/)

## Run the notebook

**Colab.** Open the notebook with the link above, select a CPU runtime, and run all cells in order. The data comes with scikit-learn, the pretrained weights are embedded, and the 24 blind human labels are already recorded.

**Local or automated review.** From the repository root, use Python 3.12 to create an isolated environment and execute a fresh copy of the notebook.

```bash
python3.12 -m venv .venv
if [ "$(uname -s)" = Linux ]; then
  .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.2.2+cpu'
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix --name python3
mkdir -p review-run
.venv/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=300 \
  --output-dir=review-run --output=executed \
  Project_Diffusion_Adversarial_Examples.ipynb
```

Open `review-run/executed.ipynb` to see the fresh results. For a review without rerunning, open the committed notebook and use its saved outputs.

## What to check

| Deliverable | Where to look |
| --- | --- |
| Three implementations | Notebook Tasks 2, 3, and 5 |
| Development sweeps, frozen settings, and contrasting attack examples | Notebook Tasks 2–5 and the [figures](figures/) |
| Required holdout attack and defense tables | Notebook Task 6 and the [attack](results/holdout-attacks.csv) and [defense](results/holdout-defenses.csv) CSVs |
| Blind human audit and discussion | Notebook Task 6, the [unlabeled grid](figures/10-blind-audit-grid.png), and the [audit readings](results/holdout-audit-labels.csv) |
| Optional FGSM defense experiment | Notebook Task 6 and the [side-by-side recovery table](results/holdout-recovery-diffusion-vs-fgsm.csv) |

## Saved results

The development set contains 200 eligible digits and the holdout contains 240. The frozen diffusion attack starts at step 15 with guidance weight 8. The FGSM strength is 0.3, the closest tested match by pixel RMSE. Guided purification starts at step 30 with guidance weight 4.

A proxy joint success requires a hit on the chosen wrong target while the independent SVM still reads the original digit. Guided diffusion reached **131/240** proxy joint successes and FGSM reached **124/240**. Among the 131 guided-diffusion cases, plain purification recovered 67 original labels, guided purification recovered 89, and direct noisy classification recovered 96. On the 124 FGSM cases, the same methods recovered 73, 88, and 99 respectively.

On the same 24 images, the blind human reading preserved **15** original labels and gave **10** joint successes. The SVM preserved **19** labels and gave **12** joint successes. The human reader marked three images ambiguous.

![Target hits, reference label preservation, and joint success across the development sweep](figures/07-diffusion-development-sweep.png)

## Explore the artifacts

Download and open the [offline HTML viewer](Diffusion_on_Digits.html) in a browser to compare the original, FGSM, guided diffusion, and purified images. To try the audit blind, start with the unlabeled grid before opening the audit CSV or the viewer's digit comparisons.

Run `python3 scripts/export_review_artifacts.py` to regenerate the standalone plots and rounded CSV tables from the committed notebook and viewer snapshot without running the models.
