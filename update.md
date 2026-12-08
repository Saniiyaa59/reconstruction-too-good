# update

> **Story:** reconstruction-based anomaly detection assumes defects are reconstructed badly.
> That holds for most defects, but **defects that remove detail get copied**, and
> only a likelihood-type score (VAE KL) catches them.

**Since last time:** diffusion on all 15 categories · localization check · bootstrap CIs · diffusion likelihood bound · pooled AE/VAE

**Today:**
1. Diffusion is the best detector overall
2. But on 4 detail-removing types, only KL catches the defect
3. KL also points at the defect
4. Diffusion likelihood bound: partly works
5. Questions

<details>
<summary>Setup: MVTec AD, models, scores</summary>

- 15 categories (5 textures, 10 objects), 73 defect types with pixel masks
- Train on normal images only (85/15 train/val split); test on the official test set
- 128×128 RGB; one model per category; 3 seeds each
- Numbers are image AUROC, mean of 3 seeds; AE and VAE at latent 1024, diffusion at t = 50

| | Train | Val | Test normal | Test defective | Defect types |
|---|---|---|---|---|---|
| All 15 | 3080 | 549 | 467 | 1258 | 73 |
| tile | 195 | 35 | 33 | 84 | 5 |
| cable | 190 | 34 | 58 | 92 | 8 |

Source: `src/mvtec/data.py`
</details>

---

## 1. Diffusion is the best detector overall

**Diffusion reconstructs better *and* detects better (.92 vs .81 for the AE).**

| | AE recon | VAE KL | Diffusion (t = 50) |
|---|---|---|---|
| Textures (5) | .80 | .66 | **.89** |
| Objects (10) | .82 | .49 | **.94** |
| All 15 | .81 | .55 | **.92** |

So "better reconstruction = worse detection" is **not** true on average. KL alone is a weak detector.

<details>
<summary>How the models were chosen</summary>

One model per category; AE (β = 0) and VAE (β = 1) at latent 1024, diffusion scored at t = 50; AUROC averaged over 3 seeds, then over categories. AE and diffusion use the better of `mean`/`max` per category (favours them); VAE uses `kl_max`.
</details>

---

## 2. On 4 detail-removing types, only KL catches the defect

**My detail measure flags 11 of 73 types as "removes detail". On 4 of them, KL clearly beats reconstruction.**

| Defect type | AE | Diffusion | VAE KL | KL − AE [95% CI] |
|---|---|---|---|---|
| tile gray_stroke | .61 | .61 | **1.00** | +.39 [+.24, +.54] |
| tile glue_strip | .54 | .69 | **.83** | +.29 [+.14, +.42] |
| cable missing_cable | .68 | .49 | **.97** | +.29 [+.13, +.46] |
| cable missing_wire | .40 | .57 | **.76** | +.36 [+.15, +.58] |

The other 7 flagged types show no clear KL win → removing detail is **necessary but not sufficient**. (Full 11-type table in Extra.)

**Why reconstruction misses them:** a smooth stroke or an empty cable slot already looks like normal surface, so the model keeps it and there is no error.

![Diffusion denoising, tile gray_stroke](results/mvtec/diffusion/defect_tile_gray_stroke_denoise.png)

**More noise doesn't fix it:**

| noise level t | what diffusion does | result |
|---|---|---|
| low (50, 100) | keeps the stroke | no error at the defect → missed |
| high (500) | removes the stroke, but repaints all the texture | error everywhere → defect doesn't stand out |

<details>
<summary>Details: CIs, models, sources</summary>

Bootstrap over test images (1000 resamples); KL − AE is **paired** (same resampled images for both). AE and diffusion use the better of `mean`/`max`. Per-type n = 10–18 images, so CIs are wide.

Source: Table 1(a) and Table 2 in [`results/mvtec/paper_tables.tex`](results/mvtec/paper_tables.tex) (`src/mvtec/paper_tables.py`). Cable figure: [missing_cable denoising](results/mvtec/diffusion/defect_cable_missing_cable_denoise.png).
</details>

---

## 3. KL also points at the defect

**KL's hottest cell lands on the gray stroke in 100% of images (chance 12%). The AE's lands there in 33%.**

| Defect type | AE error | VAE KL | Diffusion recon | Diffusion bound | chance |
|---|---|---|---|---|---|
| tile gray_stroke | .33 | **1.00** | .17 | .92 | .12 |
| tile glue_strip | .07 | .56 | .63 | **.96** | .22 |
| cable missing_cable | .36 | **.94** | .08 | .17 | .22 |
| cable missing_wire | .07 | **.57** | .10 | .10 | .09 |

**Hit rate** = how often the hottest cell of the 8×8 map touches the defect.
**Chance** = the hit rate of a randomly placed peak (bigger defects → higher chance).

![Error vs KL maps, tile gray_stroke](results/mvtec/vae/defect_tile_gray_stroke_maps.png)

<details>
<summary>How the hit rate is computed</summary>

1. Take a defective image's anomaly map (error, KL, or noise-error map).
2. Average it to the 8×8 grid (each cell = 16×16 pixels).
3. Find the hottest cell (the spot `max` / `kl_max` reads).
4. Hit = that cell contains defect pixels. Hit rate = share of defect images with a hit, averaged over 3 seeds.

Chance = share of cells touching the defect, averaged over images.

Source: Table 1(b) in [`results/mvtec/paper_tables.tex`](results/mvtec/paper_tables.tex) (`src/mvtec/localization.py`).
</details>

---

## 4. Diffusion likelihood bound: partly works

**The diffusion counterpart of KL** (noise-prediction error summed over 20 noise levels, no reconstruction).

- ✅ Tile: best detector overall (.92), wins glue_strip (.93)
- ❓ gray_stroke: localizes well (.92 hit rate) but detects only moderately (.69)
- ❌ Cable: fails (.46 / .56), so it doesn't replace KL

---

## 5. Questions

1. **4 types in 2 categories.** Broaden the evidence (synthetic smooth patches on other textures, or MVTec AD 2) or narrow the claim?
2. **The "detail removed" rule was set after seeing the data.** How should I validate or frame it?
3. **MVTec AD 2 as a held-out test?** Freeze the rule now and predict which defects KL catches. Worth the retraining, or try the cheaper synthetic test first?
4. **t = 50 was picked on the test set** (validation has no defects). OK if stated, or fix it another way?
5. **Bound on gray_stroke:** why would it localize well but score only moderately?

---

## Extra

### All 11 detail-removing types

| Defect type (n) | log2 ratio | AE | VAE KL | Diffusion (t = 50) | Diffusion bound | KL − AE [95% CI] |
|---|---|---|---|---|---|---|
| ***Clear KL win*** | | | | | | |
| tile gray_stroke (16) | −.67 | .61 | **1.00** | .61 | .69 | **+.39** [+.24, +.54] |
| tile glue_strip (18) | −.59 | .54 | .83 | .69 | **.93** | **+.29** [+.14, +.42] |
| cable missing_cable (12) | −1.33 | .68 | **.97** | .49 | .46 | **+.29** [+.13, +.46] |
| cable missing_wire (10) | −.88 | .40 | **.76** | .57 | .56 | **+.36** [+.15, +.58] |
| ***Leans KL, CI includes 0*** | | | | | | |
| tile rough (15) | −.29 | .55 | .69 | .90 | **.99** | +.14 [−.07, +.36] |
| tile oil (18) | −.16 | .58 | .66 | **1.00** | **1.00** | +.08 [−.12, +.26] |
| ***No KL advantage*** | | | | | | |
| carpet color (19) | −.54 | .60 | .58 | .45 | **.92** | −.02 [−.26, +.22] |
| carpet metal_contamination (17) | −.09 | .23 | .28 | .51 | **.78** | +.05 [−.16, +.25] |
| grid metal_contamination (11) | −.18 | .99 | .76 | **1.00** | **1.00** | −.23 [−.39, −.09] |
| wood liquid (10) | −.56 | .91 | .66 | **.92** | .89 | −.24 [−.47, −.05] |
| zipper squeezed_teeth (16) | −.22 | .91 | .49 | **1.00** | **1.00** | −.41 [−.53, −.30] |

log2 ratio < 0 = less fine detail than what should be there. AE, diffusion and bound columns show the better of mean / max.

- On grid, wood and zipper the KL is clearly *worse* than the AE (CI below 0): reconstruction already catches these (.91–1.00).
- On carpet, nothing that reconstructs catches the two types, but the bound's max score does (+.55 [+.42, +.67] and +.32 [+.16, +.46] over the AE). Its mean score does not (.03 and .58), and the bound's carpet-wide AUROC is only .41, so this is a localized signal, not a better carpet detector.

Source: `results/mvtec/data/defect_types.csv`, `results/mvtec/paper_tables.tex`.

### Diffusion at each noise level

| Defect type | t = 50 | t = 100 | t = 250 | t = 500 |
|---|---|---|---|---|
| tile gray_stroke | .61 | .61 | .43 | .48 |
| tile glue_strip | .69 | .64 | .59 | .65 |
| cable missing_cable | .49 | .51 | .61 | **.83** |
| cable missing_wire | .57 | .51 | .48 | .49 |
| *tile crack (contrast)* | *1.00* | *.93* | *.65* | *.61* |
| *all 15 categories* | ***.92*** | *.90* | *.84* | *.77* |

Higher t only helps missing_cable, and even there KL (.97) is better.

### Capacity

On cable, as the AE's latent grows, AUROC on missing_cable falls .98 → .58 and on missing_wire .61 → .38. KL beats the AE on all 4 types from latent 256 up. (Dots = mean of 3 seeds, bars = min–max over seeds.)

![Capacity figure](results/mvtec/vae/capacity_detail_removed.png)

### Pooled AE/VAE (one model for all 15 categories)

| | per-category | pooled |
|---|---|---|
| AE recon (all 15) | .81 | .75 |
| VAE KL (all 15) | .55 | .58 |
| KL on tile gray_stroke | 1.00 | .38 |
| KL on cable missing_cable | .97 | .53 |
| AE error on normal images | .0011 | .0011 |


<img width="1526" height="500" alt="image" src="https://github.com/user-attachments/assets/42d8a176-ccbc-408e-8a63-3166e12b4172" />


Per-category: train .00079 → test .00109, so test is 38% higher.
Pooled: train .00094 → test .00112, so test is 19% higher.

Same reconstruction quality, but KL's specific wins disappear. Hypothesis: KL's signal depends on the model knowing what "normal" means for *that* category.

#### Test: score KL against each category's own reference

No retraining. For each category, encode its training normals and fit a Gaussian per latent unit (mean of μ; variance = var(μ) + mean σ²). Then score KL against that reference instead of N(0, I), same `kl_max` form. The per-category VAE gets the same treatment as a control: its normals should already sit near N(0, I), so the fit should add little.

Image AUROC, mean over seeds 0–2 (per-seed values in brackets):

| | pooled, prior | pooled, category ref | per-cat, prior | per-cat, category ref |
|---|---|---|---|---|
| tile gray_stroke | .38 | **.81** (.70 / .86 / .87) | 1.00 | .99 |
| cable missing_cable | .53 | **.69** (.66 / .67 / .73) | .97 | .96 |
| tile glue_strip | .59 | .76 | .83 | .79 |
| cable missing_wire | .52 | .55 | .76 | .59 |
| all 15 categories (± sd over seeds) | .58 ± .01 | .71 ± .01 | .55 ± .02 | .65 ± .02 |

- **On the KL-win types the shared prior is part of the collapse.** The category reference brings back about two-thirds of the gray_stroke drop and a third of the missing_cable drop, while the per-category control gains nothing (1.00 → .99, .97 → .96).
- **Only partial.** Pooled + category ref stays well below the per-category model (.81 vs 1.00, .69 vs .97). The rest is the pooled encoder itself (capacity / a shared code space), which a fitted reference can't fix.
- **The overall gain is not evidence.** The fit lifts the per-category VAE by about as much overall (+.10, e.g. bottle .50 → .92) as the pooled one (+.13): normal codes don't match N(0, I) even per category. Only the gains on the KL-win types are category-specific.
- No CIs yet: the CSV stores AUROCs only, not per-image scores.

`python -m src.mvtec.category_prior --seeds 0 1 2` → `results/mvtec/data/category_prior.csv`

![Pooled VAE maps, tile gray_stroke](results/mvtec/vae_pooled/defect_tile_gray_stroke_maps.png)
