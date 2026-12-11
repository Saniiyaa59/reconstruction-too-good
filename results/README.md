# Results

Grouped by dataset, then model: `results/<dataset>/<model>/`. Each figure sits
next to the CSV it was made from (CSVs are gitignored; rerun the command to get
them). Saved models are in `runs/` (gitignored).

**Reading the names:** `b1`/`b0` = β = 1 (VAE) / β = 0 (plain autoencoder).
`_128` = image size in pixels.

## MVTec AD

| File | What it shows | Made by |
|---|---|---|
| `mvtec/data/examples_<category>_<size>.png` | One normal test image and one per defect type, at the size the models see | `python -m src.mvtec.data` |
| `mvtec/data/defect_complexity_<texture>.png` | Textures: fine detail inside each defect vs. a ring of nearby texture (log2 ratio < 0 = defect smoother), per image, with each type's KL gain | `python -m src.mvtec.defect_complexity --category tile` |
| `mvtec/data/defect_complexity_<object>.png` | Objects: detail inside each defect vs. the same spot in normal training images (< 0 = detail removed), with the normal-image range shaded | `python -m src.mvtec.defect_complexity_aligned --category cable` |
| `mvtec/data/defect_complexity_textures.png` | All 25 texture types: median log2 ratio vs. KL gain (VAE kl_max − AE recon); prints the check over blur and ring settings | `python -m src.mvtec.textures_scatter` |
| `mvtec/data/defect_types.csv` | All 73 types: detail removed or not, AE recon, VAE kl_max and KL gain, averaged over all latents and at latent 1024 | `python -m src.mvtec.defect_table` |
| `mvtec/pca/sweep_<size>.png` | PCA: image AUROC vs. k per category; black = max score, gray = mean score, colors = defect types | `python -m src.mvtec.pca` |
| `mvtec/pca/<category>_<size>.csv` | Per k and score: normal MSE, image AUROC (overall, per defect type), pixel and cell AUROC | same |
| `mvtec/vae/sweep_<size>.png` | Image AUROC (max score) vs. normal MSE: PCA curve, AE and VAE per latent size, VAE kl_max | `python -m src.mvtec.vae_experiments plot` |
| `mvtec/vae/<category>_<size>.csv` | Per model (β, latent size, seed) and score: the same metrics as the PCA CSVs | `python -m src.mvtec.vae_experiments run` |
| `mvtec/vae/defect_<category>_<defect>_maps.png` | One VAE, one defect type: 2 normal and 4 defective test images as input, reconstruction, error map, KL map | `python -m src.mvtec.defect_maps [--category --defect --run]` |
| `mvtec/vae/defect_<category>_<defect>_scatter.png` | Recon vs. KL score per test image (normal vs. that defect), with 95th-percentile-of-normal thresholds | same |
| `mvtec/vae_pooled/<category>_128.csv` | One AE / VAE trained on the normals of all 15 categories, scored per category: the same metrics as `mvtec/vae/` | `python -m src.mvtec.vae_experiments run-pooled` |
| `mvtec/vae_pooled/defect_<category>_<defect>_{maps,scatter}.png` | The maps picture and scatter above, for a pooled VAE | `python -m src.mvtec.defect_maps --run mvtec_all_128_b1_z1024_seed0` |
| `mvtec/data/category_prior.csv` | Per category, seed and defect type: image AUROC of the VAE's kl_max against the N(0, I) prior and against the category's own reference (a Gaussian fit to its training normals' codes), for the pooled and the per-category VAE at latent 1024 | `python -m src.mvtec.category_prior --seeds 0 1 2` |
| `mvtec/diffusion/<category>_128_seed<seed>.csv` | Diffusion model (one per category and seed): the same metrics at test-time noise levels t = 50, 100, 250, 500 | `python -m src.mvtec.diffusion_experiments run` |
| `mvtec/diffusion/defect_<category>_<defect>_denoise.png` | 1 normal and 3 defective test images: input, then denoised image and error map at each noise level | `python -m src.mvtec.diffusion_experiments maps --category tile --defect gray_stroke` |
| `mvtec/data/localization_<category>.csv` | Per map (AE / VAE error, VAE KL, diffusion per t), seed and defect type: median inside/outside-mask ratio, peak-cell hit rate and its chance level | `python -m src.mvtec.localization --category tile` |
| `mvtec/data/paper_table_<category>.csv` | Per method (AE / VAE scores, VAE kl_max, diffusion per t) and defect type: image AUROC with bootstrap 95% CI, AP, F1-max, AUROC minus the AE's (`vs_ae`) and minus diffusion reconstruction at t = 50 (`vs_diffusion`), each with a paired CI. All 15 categories; AE / VAE rows only where those models are saved locally (tile, cable, carpet, grid, wood, zipper) | `python -m src.mvtec.paper_tables --category tile` |
| `mvtec/data/overall_table.csv`, `mvtec/overall_table.tex` | Finding 1: image AUROC of the AE (better of mean / max), VAE kl_max, diffusion at t = 50 and the diffusion bound (each better of mean / max) per category, mean of 3 seeds, plus normal-image MSE of the AE and diffusion; means over textures, objects and all 15 | `python -m src.mvtec.overall_table` (after `paper_tables` for each category, which caches the bound scores) |
| `mvtec/paper_tables.tex` | The paper's LaTeX tables, built from those CSVs. Main table: the detail-removing types where the KL or the bound beats its own model's reconstruction (tile, cable, carpet), with AUROC [95% CI] for AE, VAE KL, diffusion recon (t = 50) and bound, KL − AE and bound − recon CIs, and localization (peak-cell hit rate, inside/outside ratio, cell AUROC). Appendix: every defect type of the 6 categories, and AP / F1-max | `python -m src.mvtec.paper_tables --combine tile cable carpet grid wood zipper` |

MVTec scores (see `src/mvtec/scoring.py`): `mean` = mean squared error over
the image; `max` = max of the smoothed error map; `kl` / `kl_max` = total / max
KL over the latent grid (VAE only). Pixel and cell AUROC grade the maps against
the ground-truth defect masks.

The 64×64 MVTec results are the first look (bottle, carpet, tile; AE seed 0
only); the 128×128 results are the main ones.
