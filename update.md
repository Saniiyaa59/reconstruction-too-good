# Office hours update

Last time: defect complexity measure and AE/VAE sweeps.
Since then: diffusion on all 15 categories (3 seeds), localization check,
bootstrap confidence intervals, diffusion likelihood bound, pooled AE/VAE.

All numbers: image AUROC, MVTec AD at 128×128, mean of 3 seeds, AE and VAE at latent 1024.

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

## 2. The 4 detail-removing types, with confidence intervals

Bootstrap over test images (1000 resamples, 3 seeds averaged). KL − AE uses a
**paired** bootstrap (both methods scored on the same resampled images). On all
4 types the KL − AE CI is above 0. AE and diffusion get the better of their
mean/max score, which favours them.

| Defect type (n) | AE | VAE KL | Diffusion recon (t = 50) | Diffusion bound | KL − AE [95% CI] |
|---|---|---|---|---|---|
| tile gray_stroke (16) | .61 | **1.00** | .61 | .69 | **+.39** [+.24, +.54] |
| tile glue_strip (18) | .54 | .83 | .69 | **.93** | **+.29** [+.14, +.42] |
| cable missing_cable (12) | .68 | **.97** | .49 | .46 | **+.29** [+.13, +.46] |
| cable missing_wire (10) | .40 | **.76** | .57 | .56 | **+.36** [+.15, +.58] |

*Models:* per-category AE and VAE at latent 1024 and diffusion (recon at t = 50, bound over 20 noise levels), 3 seeds each; AUROC and CIs averaged over seeds. AE and diffusion show the better of `mean`/`max` on each row, VAE uses `kl_max`.

Source: Table 1(a) in [`results/mvtec/paper_tables.tex`](results/mvtec/paper_tables.tex) (`src/mvtec/paper_tables.py`).

**Why reconstruction misses them:** diffusion repairs what looks abnormal. A
crack gets repaired and leaves error; a smooth stroke or an empty cable slot
already looks like plain normal surface, so it is kept.

![Diffusion denoising, tile gray_stroke](results/mvtec/diffusion/defect_tile_gray_stroke_denoise.png)

Backup: [cable missing_cable denoising](results/mvtec/diffusion/defect_cable_missing_cable_denoise.png)

---

## 3. Localization: does the score come from the defect?

Image AUROC doesn't say *why* an image scored high. Check: does the hottest
8×8 cell of each map contain defect pixels? Chance = share of cells touching
the defect.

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

---

## Backup (only if asked)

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
