# Presentation prep: answers to the professor's example questions

## 1. Model architecture

Both models are small **CNNs**, with no transformers or attention.

- **AE / VAE (`ConvVAE2D`, `src/common/vae.py`):**
  - **Encoder:** 4 conv layers (kernel 4, stride 2) that shrink the image from 128 to 8 pixels across, with 32 → 64 → 128 → 256 channels.
  - **Latent:** 1×1 convs produce μ and log σ² on an **8×8 grid**, with latent/64 channels per cell.
  - **Decoder:** mirrored transposed convs and **no skip connections**.
  - **Size:** **about 1.4M parameters** (1.38M at latent 64, 1.58M at latent 16384). β = 0 makes it the AE, β = 1 the VAE.
- **Diffusion (`src/common/diffusion.py`):** a DDPM **U-Net**.
  - **Layout:** 3 downsampling levels (128 → 64 → 32 → 16), widths 32/64/128/128, ResBlocks with GroupNorm + SiLU, a sinusoidal timestep embedding, and **skip connections**.
  - **Size:** **about 2.2M parameters**.
  - **Schedule:** T = 1000 steps with a linear β schedule.
- **Training:**
  - **Optimizer:** Adam, with early stopping on validation loss.
  - **Diffusion extras:** EMA weights; up to 40k training steps.
  - **Seeds and model count:** 3 seeds of everything, one model per category.

## 2. Evaluation metric

- **Image AUROC:** the probability that a randomly chosen defective image scores higher than a randomly chosen normal one. It needs no threshold; 0.5 is chance and 1.0 is perfect.
- **Per defect type:** that type's images vs. all normal test images.
- **Seeds:** AUROC is computed for each seed's model, then the 3 AUROCs are averaged.
- **Bootstrap 95% CI:** resample normal and defective images separately, 1000 times. KL − AE is paired: both methods are scored on the same resamples.
- **Localization hit rate:** how often the map's hottest 8×8 cell touches the defect mask, compared with chance.

## 3. Dataset size and what it looks like

- **MVTec AD:** 15 categories (5 textures, 10 objects), 73 defect types with pixel masks.
- **Training set:** 3,080 train + 549 val, all normal.
- **Test set:** 467 normal + 1,258 defective images.
- **Resolution:** resized to 128×128 RGB.
- **Small per-type samples:** 10–18 images for each key type, so the CIs are wide.
- **What to show:** [examples_tile_128.png](results/mvtec/data/examples_tile_128.png) and [examples_cable_128.png](results/mvtec/data/examples_cable_128.png) show normal and defective examples.

## 4. Qualitative results

- **Diffusion denoising:** [tile gray_stroke](results/mvtec/diffusion/defect_tile_gray_stroke_denoise.png) and [cable missing_cable](results/mvtec/diffusion/defect_cable_missing_cable_denoise.png).
- **Error map vs. KL map:** [defect_tile_gray_stroke_maps.png](results/mvtec/vae/defect_tile_gray_stroke_maps.png).
- **Pooled VAE maps:** [defect_tile_gray_stroke_maps.png](results/mvtec/vae_pooled/defect_tile_gray_stroke_maps.png).
- **Missing:** there's no cable KL-map figure. `defect_maps.py` can probably generate one for missing_cable.

## 5. Why didn't it work? Conjecture

These are things that didn't work, with a likely reason for each:

- **KL alone is a weak detector (.55).** Most defects add detail, such as cracks and scratches. Reconstruction catches those easily, and KL has little to add.
- **7 of the 11 flagged types aren't KL wins.** Removing detail is necessary but not sufficient. Some of these types are still large or high-contrast, so reconstruction catches them anyway (wood liquid, grid metal_contamination).
- **The diffusion bound fails on cable (.46/.56).** Unclear. One guess: an empty slot is plausible at every noise level, so the noise error stays low.
- **Higher noise doesn't rescue diffusion.** It removes the stroke but repaints all the texture, so the error is high everywhere.
- **The pooled model erases KL's wins.** Either it has too little capacity, or "normal" now includes smooth surfaces from other categories. The pretrained-model experiment tests exactly this.

## 6. Why did it work, and when would it stop working?

- **Why it works:** a smooth stroke or a missing part is *easy to copy*, so reconstruction error stays low. But the code for it is *unusual* for that category, so KL is high. Reconstruction asks "can I copy this?"; KL asks "is this typical?"
- **When it would stop working:**
  - **Pooled models:** when the model's idea of "normal" includes smooth surfaces. Already seen.
  - **Detail-adding defects:** reconstruction is better there.
  - **Small samples:** each conclusion rests on 10–18 images per type, in 2 categories.
  - **Resolution:** it may change at full resolution or with larger models.

## 7. Plan until December 18

1. **Synthetic gray strokes on other categories:** smooth vs. textured strokes, plus a detail dial. This tests the rule on data it wasn't tuned on.
2. **A pretrained model fine-tuned on all categories:** a stronger pooled test.
3. **The other 5 flagged types:** bootstrap CIs and the bound.
4. **Write-up:** new title, ECG dropped, then the report and blog post.
