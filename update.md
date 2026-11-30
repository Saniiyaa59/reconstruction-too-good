# update

Last time: defect complexity measure and AE/VAE sweeps.
Since then: diffusion on all 15 categories (3 seeds), localization check,
bootstrap confidence intervals, diffusion likelihood bound, pooled AE/VAE.

All numbers: image AUROC, MVTec AD at 128×128, mean of 3 seeds, AE and VAE at latent 1024.

---

## 0. Dataset: MVTec AD

Industrial inspection images, 15 categories: **5 textures** (carpet, grid, leather,
tile, wood) and **10 objects** (bottle, cable, capsule, hazelnut, metal_nut, pill,
screw, toothbrush, transistor, zipper). **73 defect types** in total, each with
pixel-level ground-truth masks.

- **Training uses normal images only.** The official train set (all normal) is split 85% train / 15% validation (fixed seed); validation is used for early stopping.
- **Test set** = the official test set: normal images plus every defect type, with masks (all-zero for normal images). Defects appear only here.
- **Preprocessing:** resized to 128×128, kept in RGB (carpet has a "color" defect), scaled to [0, 1], no per-image normalization. At 128×128 the smallest defect still covers about 6 pixels (64×64 was tried first and lost small defects).
- **One model per category** (except the pooled AE/VAE, trained on all 15 together).
- Objects are photographed from a fixed camera, so a pixel shows the same part in every image; this is what the object version of the detail measure relies on.

| | Train | Val | Test normal | Test defective | Defect types |
|---|---|---|---|---|---|
| **All 15** | 3080 | 549 | 467 | 1258 | 73 |
| tile | 195 | 35 | 33 | 84 | 5: crack, glue_strip, gray_stroke, oil, rough |
| cable | 190 | 34 | 58 | 92 | 8: bent_wire, cable_swap, combined, cut_inner_insulation, cut_outer_insulation, missing_cable, missing_wire, poke_insulation |

Per category: train 51 (toothbrush) to 332 (hazelnut) images; 10–21 defect images per
type for the 4 key types, so per-type CIs are wide.

Source: `src/mvtec/data.py` (`load_splits`).

---

## 1. Headline

Diffusion reconstructs better **and** detects better on average (.92 vs .81).
But on 4 detail-removing types, in tile and cable, reconstruction (AE and
diffusion) keeps the defect and misses it, while likelihood-type scores catch
it: VAE KL on all 4, the diffusion bound on glue_strip.

| | AE recon | VAE KL | Diffusion (t = 50) |
|---|---|---|---|
| Textures (5) | .80 | .66 | **.89** |
| Objects (10) | .82 | .49 | **.94** |
| All 15 | .81 | .55 | **.92** |

*Models:* one model per category; AE (β = 0) and VAE (β = 1) at latent 1024, diffusion scored at t = 50; each AUROC averaged over 3 seeds, then over categories. AE and diffusion use the better of `mean`/`max` per category, VAE uses `kl_max`.

Source: README finding 1 (`src/mvtec/diffusion_experiments.py`, `src/mvtec/vae_experiments.py`).

---

## 2. Detail-removing types: 11 flagged, 4 clear KL wins

The detail measure flags 11 of the 73 defect types as removing detail, but only
4 are clear KL wins (KL − AE CI above 0). Removing detail is necessary but not
sufficient.

Bootstrap over test images (1000 resamples, 3 seeds averaged). KL − AE uses a
**paired** bootstrap (both methods scored on the same resampled images). AE and
diffusion get the better of their mean/max score, which favours them.

| Defect type (n) | log2 ratio | AE | VAE KL | Diffusion recon (t = 50) | Diffusion bound | KL − AE [95% CI] |
|---|---|---|---|---|---|---|
| ***Clear KL win (CI above 0)*** | | | | | | |
| tile gray_stroke (16) | −.67 | .61 | **1.00** | .61 | .69 | **+.39** [+.24, +.54] |
| tile glue_strip (18) | −.59 | .54 | .83 | .69 | **.93** | **+.29** [+.14, +.42] |
| cable missing_cable (12) | −1.33 | .68 | **.97** | .49 | .46 | **+.29** [+.13, +.46] |
| cable missing_wire (10) | −.88 | .40 | **.76** | .57 | .56 | **+.36** [+.15, +.58] |
| ***Leans KL, CI includes 0*** | | | | | | |
| tile rough (15) | −.29 | .55 | .69 | .90 | **.99** | +.14 [−.07, +.36] |
| tile oil (18) | −.16 | .58 | .66 | **1.00** | **1.00** | +.08 [−.12, +.26] |
| ***No KL advantage*** | | | | | | |
| carpet color (19) | −.54 | **.60** | .58 | .45 | — | −.02 |
| carpet metal_contamination (17) | −.09 | .23 | .28 | **.51** | — | +.05 |
| grid metal_contamination (11) | −.18 | .99 | .76 | **1.00** | — | −.23 |
| wood liquid (10) | −.56 | .91 | .66 | **.92** | — | −.24 |
| zipper squeezed_teeth (16) | −.22 | .91 | .49 | **1.00** | — | −.41 |

*Models:* per-category AE and VAE at latent 1024 and diffusion (recon at t = 50, bound over 20 noise levels), 3 seeds each; AUROC and CIs averaged over seeds. AE and diffusion show the better of `mean`/`max` on each row, VAE uses `kl_max`. log2 ratio < 0 = less fine detail than what should be there.

Source: tile and cable rows from Table 1(a) and Table 2 in [`results/mvtec/paper_tables.tex`](results/mvtec/paper_tables.tex) (`src/mvtec/paper_tables.py`); the other 5 from `results/mvtec/data/defect_types.csv` and the diffusion CSVs. CIs and the bound for those 5 still need the saved models on the SCC.

**Why reconstruction misses them:** diffusion repairs what looks abnormal. A
crack gets repaired and leaves error; a smooth stroke or an empty cable slot
already looks like plain normal surface, so it is kept.

![Diffusion denoising, tile gray_stroke](results/mvtec/diffusion/defect_tile_gray_stroke_denoise.png)

**Raising the noise level doesn't fix it.** In the figure above, diffusion fails on
gray_stroke in two different ways depending on t:

| t | what diffusion does (denoised columns) | result (error columns) |
|---|---|---|
| low (50, 100) | **keeps** the stroke | no error at the defect → missed |
| high (500) | **removes** the stroke, but also repaints all the normal speckle with a new pattern | error everywhere (scale 0.002 → 0.035), so the defect doesn't stand out |

At low noise diffusion keeps the stroke; at high noise it removes it but repaints
all the normal texture too, so the error is just as high on normal images. Per-noise-level
AUROC is in the backup section.

Backup: [cable missing_cable denoising](results/mvtec/diffusion/defect_cable_missing_cable_denoise.png)

---

## 3. Localization: does the score come from the defect?

Image AUROC only says *whether* a defective image scores higher than a normal one,
not *why*. A model could score an image high because of some unrelated patch.
This checks whether the score actually comes from the defect.

**How the hit rate works:**
1. Take a defective test image's anomaly map (error map, KL map, or noise-error map).
2. Average it down to the 8×8 grid (each cell = a 16×16 block), so every map is compared at the same resolution.
3. Find the single hottest cell. This is the spot the `max` / `kl_max` scores read.
4. **Hit** = that cell contains defect pixels (from the ground-truth mask).
5. **Hit rate** = share of defect images with a hit, averaged over 3 seeds.

**Chance** = the hit rate a randomly placed peak would get = the share of cells
touching the defect, averaged over images. A big defect touches many cells, so
chance is higher; a hit rate means something only next to its chance level.

Read the table as: KL's hottest cell lands on the gray stroke in 100% of images (chance 12%);
the AE's lands there in 33%.

| Defect type | AE error | VAE KL | Diffusion recon | Diffusion bound | chance |
|---|---|---|---|---|---|
| tile gray_stroke | .33 | **1.00** | .17 | .92 | .12 |
| tile glue_strip | .07 | .56 | .63 | **.96** | .22 |
| cable missing_cable | .36 | **.94** | .08 | .17 | .22 |
| cable missing_wire | .07 | **.57** | .10 | .10 | .09 |

*Models:* same models as above (AE / VAE at latent 1024, diffusion recon at t = 50 and the bound); maps are the smoothed error / noise-error maps and the VAE's KL map; hit rate averaged over 3 seeds.

Source: Table 1(b) in [`results/mvtec/paper_tables.tex`](results/mvtec/paper_tables.tex) (`src/mvtec/localization.py`).

![Error vs KL maps, tile gray_stroke](results/mvtec/vae/defect_tile_gray_stroke_maps.png)

---

## 4. Diffusion likelihood bound

Besides reconstruction, the diffusion model's noise-prediction error, summed
over 20 noise levels with the DDPM weights, approximates its likelihood bound.
It is the diffusion counterpart of the VAE's KL (a likelihood-type score, no
reconstruction).

- On tile it is the best detector overall (.92 [.88, .96]) and wins glue_strip (.93).
- On gray_stroke it **localizes** well (hit rate .92) but **detects** only moderately (AUROC .69). Unexplained.
- On cable it fails (.46 / .56), so it does not replace the KL.

Source: `src/common/diffusion.py` (`noise_error_set`, `bound_weight`); numbers in Table 1.

---

## 5. Questions

1. The positive result rests on **4 types in 2 categories**. Broaden the
   evidence (e.g. a synthetic smooth-patch vs. textured-patch test on other
   textures, using the trained models) or narrow the claim?
2. The "detail removed" rule was set after looking at the data. How should I
   validate or frame it?
3. Why might the diffusion bound localize gray_stroke well but score it only moderately?
4. **MVTec AD 2 as a held-out test?** Freeze the detail rule now and predict, on
   unseen data, which defects KL catches and reconstruction misses. That would
   answer the "rule set after looking at the data" concern. Costs: full retraining
   (8 categories × AE/VAE/diffusion × 3 seeds), high-resolution images downsampled
   to 128×128, ground truth only for `test_public`, and per-defect-type labels may
   not exist (the per-image detail ratio would still work). Worth it, or do the
   cheaper synthetic smooth-patch test first?
5. **Choosing t = 50 and latent 1024.** t = 50 is the best noise level on the test
   set (.92, falling steadily to .77 at t = 500); validation has only normal
   images, so t can't be picked by AUROC there. Latent 1024 is a middle setting
   (AE average .80–.83 across latents). Is picking t on test results acceptable
   if stated, or should I fix it another way (e.g. lowest t, or by validation
   noise-prediction loss)?

---

## Extra

**Diffusion reconstruction at each noise level** (image AUROC):

| Defect type | t = 50 | t = 100 | t = 250 | t = 500 |
|---|---|---|---|---|
| tile gray_stroke | .61 | .61 | .43 | .48 |
| tile glue_strip | .69 | .64 | .59 | .65 |
| cable missing_cable | .49 | .51 | .61 | **.83** |
| cable missing_wire | .57 | .51 | .48 | .49 |
| *tile crack (contrast)* | *1.00* | *.93* | *.65* | *.61* |
| *all 15 categories* | ***.92*** | *.90* | *.84* | *.77* |

*Models:* per-category diffusion, 3 seeds averaged; better of `mean`/`max` per row (per category for the last row).
Higher t only helps missing_cable (the missing cable gets repainted), and even there KL (.97) is better.
t = 50 was picked because it is best overall on the test set (validation has no defects).

**Capacity:** on cable, as the AE's latent grows, AUROC on missing_cable falls
.98 → .58 and on missing_wire .61 → .38. KL beats the AE on all 4 types from latent 256 up.

*Models:* per-category AE and VAE across all 5 latent sizes (64 to 16384), averaged over 3 seeds at each size.

![Capacity figure](results/mvtec/vae/capacity_detail_removed.png)

**Pooled AE/VAE** (one model on all 15 categories): reconstruction AUROC .81 → .75;
KL on gray_stroke 1.00 → .38, missing_cable .97 → .53.

*Models:* one AE and one VAE trained on the normals of all 15 categories at latent 1024, 3 seeds, scored on each category's test set; compared with the per-category models at latent 1024.

![Pooled VAE maps, tile gray_stroke](results/mvtec/vae_pooled/defect_tile_gray_stroke_maps.png)

**Which 11 types are flagged as detail-removing:** `results/mvtec/data/defect_types.csv`
(`src/mvtec/defect_table.py`). 4 are clear KL wins; tile rough and oil lean
towards KL but their CIs include 0.
