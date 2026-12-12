# When Reconstruction Generalizes Too Well: Detail-Removing Defects and the Likelihood Terms That Catch Them

**Which defects does reconstruction-based anomaly detection miss, and why?**

A model trained only on normal images is supposed to reconstruct defects badly,
so a high reconstruction error flags a defect. But a model that reconstructs
well can also reproduce the defect, and then the defect leaves no error. We
study when that happens on MVTec AD with an autoencoder (AE), a VAE and a
diffusion model.

**In short:**

- Better reconstruction does **not** hurt detection on average: the diffusion
  model reconstructs best and also detects best (.92 image AUROC from its
  reconstruction, .93 from its likelihood bound, vs. .81 for the AE).
- The failure is narrow: defects that **remove detail** (a smooth stroke, a
  missing cable) look like plain normal surface, so reconstruction copies them
  and they leave no error.
- What reconstruction misses, each model's **likelihood term** partly sees,
  and each sees a different part. The VAE's KL catches the gray stroke and the
  missing cable parts and points at where they are; the diffusion model's bound
  catches smooth texture defects (glue strip, carpet). Neither covers all of
  them, so they complement reconstruction rather than replace it.
- A larger bottleneck makes the AE copy the missing parts, and one VAE shared
  by all categories loses the KL wins, partly because of its shared prior.

All numbers are image AUROC on MVTec AD at 128×128, mean of 3 seeds, AE and
VAE at latent size 1024, unless stated otherwise.

## Findings

### 1. The best reconstructor is also the best detector

The diffusion model reconstructs normal images better than the AE in all 15
categories (about 3× lower error: 1.3× to 5.8× per category, median 3.0×), and it beats or ties the AE in
every category.

| | AE recon | VAE KL | Diffusion recon (t = 50) | Diffusion bound |
|---|---|---|---|---|
| Textures (5) | .80 | .66 | .89 | **.95** |
| Objects (10) | .82 | .49 | **.94** | .91 |
| All 15 | .81 | .55 | .92 | **.93** |

The diffusion model's likelihood bound, its counterpart of the VAE's KL, is
about as good as its reconstruction overall: better on textures, worse on
objects (higher in 4 categories, lower in 7, tied in 4). Unlike the KL, it is a
strong detector on its own. Per category:
[overall_table.tex](results/mvtec/overall_table.tex).

### 2. Reconstruction copies defects that remove detail

Diffusion starts from the image plus a little noise and repairs what looks
abnormal. A crack gets repaired, which leaves error. A smooth gray stroke
already looks like plain surface, so it is kept, and the error map shows
nothing there:

![Diffusion denoising on tile gray_stroke](results/mvtec/diffusion/defect_tile_gray_stroke_denoise.png)

*Tile, diffusion model: input (defect outlined in red), denoised image and error
map at noise levels t = 50 to 500. The stroke is still there after denoising at t = 50 to 250.
Cable: [missing_cable](results/mvtec/diffusion/defect_cable_missing_cable_denoise.png).*

More noise does not fix this. At low t the model keeps the stroke; at high t it
removes the stroke but repaints all the texture, so the error is high
everywhere and the defect does not stand out:

| Defect type | t = 50 | t = 100 | t = 250 | t = 500 |
|---|---|---|---|---|
| tile gray_stroke | .61 | .61 | .43 | .48 |
| tile glue_strip | .69 | .64 | .59 | .65 |
| cable missing_cable | .49 | .51 | .61 | **.83** |
| cable missing_wire | .57 | .51 | .48 | .49 |
| *tile crack (contrast)* | *1.00* | *.93* | *.65* | *.61* |
| *all 15 categories* | ***.92*** | *.90* | *.84* | *.77* |

Higher t helps only missing_cable, and even there the KL (.97) is better.

To test this beyond examples, we measure for every one of the 73 defect types
whether the defect has less fine detail than what should be there (see
[Setup](#setup)). This flags 11 types. On textures, the smoother the defect,
the more the VAE's KL gains over AE reconstruction:

![Texture defect types: smoothness vs. KL gain](results/mvtec/data/defect_complexity_textures.png)

*All 25 texture defect types. x: median log2 ratio of fine detail inside the
defect vs. the surrounding surface (< 0 = smoother). y: VAE KL AUROC minus AE
AUROC, averaged over latent sizes. Every type where KL gains is on the smooth
side (Spearman ρ between −.40 and −.59 across blur and ring settings).*

### 3. Each model's likelihood term catches a different part

Both models have a term that scores how unlikely an image is, not only how well
it is reconstructed: the VAE's KL and the diffusion model's bound. Comparing
each with its own model's reconstruction, 7 of the 11 detail-removing types are
clearly caught by one of them (bootstrap 95% CI above 0, in bold):

| Defect type (n) | AE recon | VAE KL | KL − AE [95% CI] | Diffusion recon | Diffusion bound | Bound − recon [95% CI] |
|---|---|---|---|---|---|---|
| tile gray_stroke (16) | .61 | 1.00 | **+.39** [+.24, +.54] | .61 | .69 | +.08 [−.12, +.27] |
| cable missing_wire (10) | .40 | .76 | **+.36** [+.15, +.58] | .57 | .56 | −.01 [−.12, +.11] |
| cable missing_cable (12) | .68 | .97 | **+.29** [+.13, +.46] | .49 | .46 | −.03 [−.09, +.04] |
| tile glue_strip (18) | .54 | .83 | **+.29** [+.14, +.42] | .69 | .93 | **+.25** [+.10, +.42] |
| tile rough (15) | .55 | .69 | +.14 [−.07, +.36] | .90 | .99 | **+.09** [+.02, +.19] |
| carpet metal_contamination (17) | .23 | .28 | +.05 [−.16, +.25] | .51 | .78 | **+.27** [+.14, +.40] |
| carpet color (19) | .60 | .58 | −.02 [−.26, +.22] | .45 | .92 | **+.47** [+.30, +.65] |

- **The KL alone** catches the gray stroke and the missing cable parts, where
  the diffusion bound is no better than reconstruction.
- **The bound alone** catches the smooth carpet defects and tile rough, where
  the KL is no better than the AE.
- **Both** catch glue_strip.

The other 4 flagged types:

| Defect type (n) | AE recon | VAE KL | KL − AE [95% CI] | Diffusion recon | Diffusion bound |
|---|---|---|---|---|---|
| tile oil (18) | .58 | .66 | +.08 [−.12, +.26] | 1.00 | 1.00 |
| grid metal_contamination (11) | .99 | .76 | −.23 [−.39, −.09] | 1.00 | 1.00 |
| wood liquid (10) | .91 | .66 | −.24 [−.47, −.05] | .92 | .89 |
| zipper squeezed_teeth (16) | .91 | .49 | −.41 [−.53, −.30] | 1.00 | 1.00 |

On carpet the bound's gain comes from its `max` score only: its `mean` score
gives .03 on color and .58 on metal_contamination. Full 11-type table with the
detail ratios: `results/mvtec/data/defect_types.csv`.

So the failure is in the reconstruction *score*, not in the models: the
diffusion model that copies a carpet defect still finds it unlikely. On the
other 4 flagged types (tile oil, grid metal_contamination, wood liquid, zipper
squeezed_teeth) diffusion reconstruction already scores .92 or more. The two
terms differ as detectors: the bound is strong on its own (.93 overall, see
finding 1), the KL is not (.55).

### 4. The KL map points at the defect

The VAE's KL is computed per cell of an 8×8 latent grid, so it gives a map. On
gray_stroke the AE's error map shows nothing at the stroke, while the KL map
lights up on it:

![AE/VAE error vs. KL maps on tile gray_stroke](results/mvtec/vae/defect_tile_gray_stroke_maps.png)

*Tile, VAE: input, reconstruction, error map and KL map for 2 normal and 4
gray_stroke test images.*

| | Peak cell on defect (chance) | Inside / outside ratio | Cell AUROC |
|---|---|---|---|
| tile gray_stroke, AE error | 33% (12%) | 1.12 | .56 |
| tile gray_stroke, VAE KL | **100%** (12%) | **2.02** | **.89** |
| cable missing_cable, AE error | 36% (22%) | **2.49** | **.86** |
| cable missing_cable, VAE KL | **94%** (22%) | 1.65 | .83 |

On gray_stroke the KL localizes better by every measure. On missing_cable the
AE's error *is* raised inside the empty slot, about as much as the KL, but its
highest point usually lies elsewhere, while the KL's peak lands in the slot in
94% of images. The diffusion bound's map also peaks on the gray stroke (92% of
images), but not high enough to separate those images from normal ones (image
AUROC .69).

### 5. A larger bottleneck makes the AE copy the missing parts

![AE vs. KL across latent sizes](results/mvtec/vae/capacity_detail_removed.png)

*Image AUROC of AE reconstruction and VAE KL across latent sizes on the 4
types; last panel: AE error on normal test images. Dots: mean of 3 seeds; bars:
lowest and highest seed.*

On cable, as the latent grows and the AE reconstructs normal images better, its
AUROC on missing_cable falls from .98 to .58 and on missing_wire from .61 to
.38: it learns to fill in the empty slot. Tile does not show a clean trend
(gray_stroke jumps to .90 at latent 4096). The KL beats the AE on all 4 types
from latent 256 up.

### 6. One model for all categories loses the KL wins

A pooled AE/VAE trained on the normal images of all 15 categories reconstructs
normal images as well as the per-category models (AE error on normal test
images .0011 for both; test error is 38% above train error per category and
19% above it pooled), but the KL wins disappear:

| | Per category | Pooled | Pooled, category reference |
|---|---|---|---|
| AE recon, all 15 | .81 | .75 | |
| VAE KL, tile gray_stroke | 1.00 | .38 | .81 |
| VAE KL, cable missing_cable | .97 | .53 | .69 |

The pooled VAE's prior N(0, I) is shared by all categories, so a smooth patch
can look typical because it is typical *somewhere*. Scoring the pooled KL against
each category's own reference (a Gaussian fit to that category's normal codes,
no retraining) brings back about two-thirds of the gray_stroke drop and a third
of the missing_cable drop. The same fit does nothing for the per-category VAE on
these types (1.00 → .99, .97 → .96), so the shared prior explains part of the
collapse and the pooled encoder the rest. (Overall AUROC does not separate the
two: the fit lifts the per-category VAE almost as much, .55 → .65, as the pooled
one, .58 → .71.)

**How the category reference is fit.** For each category, encode its training
normals and fit a Gaussian per latent unit (mean = mean of μ; variance =
var(μ) + mean σ²). Score the KL against it instead of N(0, I), in the same
`kl_max` form. On all four KL-win types (mean of seeds 0–2):

| | Pooled, prior | Pooled, category ref | Per category, prior | Per category, category ref |
|---|---|---|---|---|
| tile gray_stroke | .38 | .81 | 1.00 | .99 |
| cable missing_cable | .53 | .69 | .97 | .96 |
| tile glue_strip | .59 | .76 | .83 | .79 |
| cable missing_wire | .52 | .55 | .76 | .59 |

There are no CIs for this test: `category_prior.csv` stores AUROCs, not
per-image scores. Pooled maps:
[tile gray_stroke](results/mvtec/vae_pooled/defect_tile_gray_stroke_maps.png).

## Limits

- **Few types, few categories.** The KL wins are all in tile and cable and the
  bound's in tile and carpet, with 10–18 test images per type, so per-type CIs
  are wide.
- **Detail removal marks where reconstruction *can* fail, not where it must.**
  On 4 of the 11 flagged types diffusion reconstruction already catches the
  defect, and on 3 of those the KL is clearly worse than the AE (grid
  metal_contamination, wood liquid, zipper squeezed_teeth).
- **Post-hoc rule.** The detail measure differs for textures and objects, and
  the "detail removed" threshold was set after looking at the data.
- **t = 50 was picked on the test set** (the validation split has no defects).
- **The bound's carpet gains rest on its `max` score;** its `mean` score does
  not catch the carpet defects.
- **The category-reference test has no CIs** (AUROCs only).
- **Pooled comparison covers the AE and VAE only;** there is no pooled diffusion model.
- **Small models at 128×128;** results may change at full resolution.

## Setup

**Data.** MVTec AD: 15 industrial categories (5 textures, 10 objects), 73
defect types with pixel-level masks. Images resized to 128×128 RGB. Normal
training images are split 85/15 (train / val); the official test set (normal +
defective) is used for evaluation.

| | Train | Val | Test normal | Test defective | Defect types |
|---|---|---|---|---|---|
| All 15 | 3080 | 549 | 467 | 1258 | 73 |
| tile | 195 | 35 | 33 | 84 | 5 |
| cable | 190 | 34 | 58 | 92 | 8 |

**Models.**

| Model | Details |
|---|---|
| AE / VAE | ConvVAE2D with an 8×8 latent grid; β = 0 is the AE, β = 1 the VAE. Latent sizes 64–16384, 3 seeds, one model per category (450 models) |
| Pooled AE / VAE | one model on all 15 categories, latent 1024, 3 seeds |
| Diffusion | small DDPM U-Net per category, 3 seeds (45 models); EMA weights, early stopping on validation loss |

**Scores.**

| Score | What it is |
|---|---|
| `mean` / `max` | mean of the reconstruction error map, or max of the map after Gaussian smoothing (σ = 4 px) |
| `kl_max` | largest per-cell KL of the VAE's 8×8 latent grid |
| Diffusion recon | noise the image to step t ∈ {50, 100, 250, 500}, denoise with deterministic DDIM, then `mean` / `max` of the error |
| Diffusion bound | noise-prediction error summed over 20 steps with the ELBO weights (the diffusion counterpart of the KL term) |

For the AE and diffusion, tables show the better of `mean` and `max` on each
row, which favours them over the KL.

**Detail measure.** Detail map = |gray − blurred gray|. Textures: detail
inside the defect mask vs. a ring of surface around it. Objects: detail at the
defect spot vs. the same spot in normal images. A type counts as "detail
removed" if its median log2 ratio is below 0 (textures) or below the 5th
percentile of a null built from normal images (objects).

**Evaluation.** Image AUROC overall and per defect type; bootstrap 95% CIs
(1000 resamples, normal and defective images resampled separately, paired
across methods); AP and F1-max. Localisation: average each defect image's map
to the 8×8 grid (16×16 px per cell) and check whether its hottest cell contains
defect pixels (peak-cell hit rate; chance = share of cells touching the
defect), plus the inside/outside ratio and cell AUROC. Details in [results/README.md](results/README.md).

## Reproducing the findings

| Finding | Command | Output |
|---|---|---|
| 1 | `python -m src.mvtec.overall_table` | `results/mvtec/overall_table.tex` |
| 2, denoising | `python -m src.mvtec.diffusion_experiments maps --category tile --defect gray_stroke` | `results/mvtec/diffusion/` |
| 2, detail measure | `python -m src.mvtec.defect_table`, `python -m src.mvtec.textures_scatter` | `defect_types.csv`, `defect_complexity_textures.png` |
| 3 | `python -m src.mvtec.paper_tables --category tile` (and cable, carpet), then `--combine tile cable carpet grid wood zipper` | `paper_table_<category>.csv` (`vs_ae`, `vs_diffusion`), `results/mvtec/paper_tables.tex` |
| 4 | `python -m src.mvtec.defect_maps`, `python -m src.mvtec.localization --category tile`, `python -m src.mvtec.cell_auroc_by_type --category tile` | maps, `localization_<category>.csv`, `cell_auroc_by_type_<category>.csv` |
| 5 | `python -m src.mvtec.capacity_figure` | `results/mvtec/vae/capacity_detail_removed.png` |
| 6 | `python -m src.mvtec.vae_experiments run-pooled`, `python -m src.mvtec.category_prior --seeds 0 1 2` | `results/mvtec/vae_pooled/`, `category_prior.csv` |

These read the trained models in `results/runs/` (gitignored) and the CSVs the
experiments wrote; see [Usage](#usage) to train them. Every output is described
in [results/README.md](results/README.md).

## Repo structure

```
.
├── src/                    # run as modules from the repo root: python -m src.mvtec.data
│   ├── common/
│   │   ├── paths.py        # data and results locations
│   │   ├── evaluate.py     # AUROC and summaries
│   │   ├── vae.py          # conv VAE (β = 0 gives the AE)
│   │   ├── diffusion.py    # small DDPM U-Net; DDIM reconstruction; noise error and bound
│   │   ├── train.py        # train one VAE; save and load runs
│   │   └── plots.py        # shared figure styling
│   ├── mvtec/
│   │   ├── data.py         # MVTec AD loader + 85/15 train/val split
│   │   ├── scoring.py      # error and KL maps; image, pixel and cell AUROC
│   │   ├── pca.py          # PCA capacity sweep (baseline)
│   │   ├── vae_experiments.py            # AE and VAE, per category and pooled: train and score
│   │   ├── overall_table.py              # finding 1: AE / VAE KL / diffusion AUROC in every category
│   │   ├── defect_maps.py                # one defect type: error vs. KL maps
│   │   ├── defect_complexity.py          # textures: defect detail vs. surrounding ring
│   │   ├── defect_complexity_aligned.py  # objects: defect detail vs. same spot in normal images
│   │   ├── textures_scatter.py           # all texture types: detail vs. KL gain
│   │   ├── defect_table.py               # all 73 types: detail removed?, KL gain
│   │   ├── diffusion_experiments.py      # diffusion: train and score at noise levels 50-500, denoising picture
│   │   ├── localization.py               # is the map high inside the defect mask?
│   │   ├── paper_tables.py               # bootstrap CIs, AP, F1-max; LaTeX tables
│   │   ├── capacity_figure.py            # AE vs. KL AUROC across latent sizes
│   │   ├── cell_auroc_by_type.py         # per-type cell AUROC of the error and KL maps
│   │   └── category_prior.py             # VAE KL against each category's own reference
├── scripts/
│   ├── scc_mvtec.sh               # SCC GPU array job: AE + VAE, one task per category
│   ├── scc_mvtec_pooled.sh        # SCC GPU array job: pooled AE + VAE, train only
│   ├── scc_mvtec_pooled_score.sh  # SCC GPU job: score the pooled models per category
│   ├── scc_mvtec_category_prior.sh # SCC CPU job: category-reference KL, seeds 0-2
│   └── scc_mvtec_diffusion.sh     # SCC GPU job: one diffusion model (category, seed as arguments)
├── paper/                  # LaTeX source of the paper (make sync; make)
├── results/                # see results/README.md for what each file shows
│   ├── mvtec/{data,pca,vae,vae_pooled,diffusion}/
│   ├── mvtec/paper_tables.tex     # LaTeX tables for the paper
│   ├── mvtec/overall_table.tex    # finding 1 table, per category
│   └── runs/               # saved models, one folder per run (gitignored)
└── data/                   # downloaded and cached splits (gitignored)
```

## Installation

Requires Python 3.13. On Apple Silicon, use a native arm64 Python (e.g. from
python.org) so pip installs a torch build with MPS support.

```bash
git clone https://github.com/Saniiyaa59/reconstruction-too-good.git
cd reconstruction-too-good
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
python -m src.mvtec.data                               # build splits for the categories in data/mvtec/
python -m src.mvtec.vae_experiments run --device mps   # AE + VAE per category: train (or load) and score
python -m src.mvtec.vae_experiments run-pooled --device mps   # one AE + VAE on all categories
python -m src.mvtec.diffusion_experiments run --categories tile --device mps   # diffusion: train (or load) and score
python -m src.mvtec.diffusion_experiments maps --category tile --defect gray_stroke   # denoising picture
python -m src.mvtec.defect_maps                        # tile/gray_stroke error vs. KL maps
python -m src.mvtec.defect_complexity --category tile          # defect detail per type (textures)
python -m src.mvtec.defect_complexity_aligned --category cable # defect detail per type (objects)
python -m src.mvtec.defect_table                       # 73-type table (CSV)
python -m src.mvtec.localization --category tile --device mps  # localisation per defect type
python -m src.mvtec.paper_tables --category tile --device mps  # AUROC with bootstrap CIs, AP, F1-max
python -m src.mvtec.paper_tables --combine tile cable carpet grid wood zipper   # LaTeX tables for the paper
python -m src.mvtec.capacity_figure                    # capacity figure
```

On BU's SCC, diffusion runs one job per category and seed:
`qsub scripts/scc_mvtec_diffusion.sh cable 1`.

## Background

Final project for CS599 "Deep Visual Generative Models" at Boston University.
All experiments are done; the study is being written up as a paper. An earlier
ECG5000 pilot lives on the `ecg` branch.

## References

- Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection" (CVPR 2019)
- Nalisnick et al., "Do Deep Generative Models Know What They Don't Know?" (ICLR 2019)
- Bauer, Nakajima & Müller, "Self-Supervised Training with Autoencoders for Visual Anomaly Detection" (arXiv:2206.11723)
- Yong & Brintrup, "Do Autoencoders Need a Bottleneck for Anomaly Detection?" (arXiv:2202.12637)
- Zhang et al., "DiffusionAD: Norm-guided One-step Denoising Diffusion for Anomaly Detection" (arXiv:2303.08730)
- Serrà et al., "Input Complexity and Out-of-Distribution Detection with Likelihood-based Generative Models" (ICLR 2020)

## License

MIT
