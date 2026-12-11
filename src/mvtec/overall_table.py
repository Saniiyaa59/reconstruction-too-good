"""Finding 1: image AUROC of AE reconstruction, VAE KL and diffusion reconstruction in every category.

Reads the per-category CSVs the experiments already wrote; nothing is retrained or rescored.

    AE        : beta = 0, latent 1024, the better of the mean and max scores in each category
    VAE KL    : beta = 1, latent 1024, kl_max
    Diffusion : reconstruction at noise level t = 50, the better of mean and max in each category
    normal MSE: reconstruction error on normal test images (AE vs. diffusion), the "reconstructs
                better" half of the claim

Each AUROC is the mean over seeds 0-2, taken before picking mean vs. max, so the pick is made once
per category and favours the AE and diffusion over the KL. Rows: every category, then the mean over
the 5 textures, the 10 objects and all 15. Writes results/mvtec/data/overall_table.csv and
results/mvtec/overall_table.tex.

    python -m src.mvtec.overall_table
"""
import csv

import numpy as np

from src.common import paths
from src.common.evaluate import write_csv

TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
SEEDS = [0, 1, 2]
LATENT, NOISE, SIZE = 1024, 50, 128


def mean_over_seeds(rows, key):
    """Mean of `key` over the seeds in `rows`; fails if a seed is missing."""
    seeds = sorted(int(r["seed"]) for r in rows)
    if seeds != SEEDS:
        raise ValueError(f"expected seeds {SEEDS}, got {seeds}")
    return float(np.mean([float(r[key]) for r in rows]))


def category_row(category):
    vae = list(csv.DictReader(open(paths.RESULTS_DIR / "mvtec" / "vae" / f"{category}_{SIZE}.csv")))
    vae = [r for r in vae if int(r["latent_dim"]) == LATENT]
    diff = [r for f in SEEDS
            for r in csv.DictReader(open(paths.RESULTS_DIR / "mvtec" / "diffusion" / f"{category}_{SIZE}_seed{f}.csv"))
            if int(r["noise"]) == NOISE]

    def pick(rows, scores):
        return max((mean_over_seeds([r for r in rows if r["score"] == s], "auroc"), s) for s in scores)

    ae_rows = [r for r in vae if float(r["beta"]) == 0]
    ae, ae_score = pick(ae_rows, ["mean", "max"])
    kl, _ = pick([r for r in vae if float(r["beta"]) == 1], ["kl_max"])
    dm, dm_score = pick(diff, ["mean", "max"])
    return {"category": category, "kind": "texture" if category in TEXTURES else "object",
            "ae": ae, "ae_score": ae_score, "vae_kl": kl, "diffusion": dm, "diffusion_score": dm_score,
            "ae_normal_mse": mean_over_seeds([r for r in ae_rows if r["score"] == "mean"], "normal_mse"),
            "diffusion_normal_mse": mean_over_seeds([r for r in diff if r["score"] == "mean"], "normal_mse")}


def summary(rows, name):
    return {"category": name, **{k: float(np.mean([r[k] for r in rows]))
                                 for k in ["ae", "vae_kl", "diffusion", "ae_normal_mse", "diffusion_normal_mse"]}}


def latex(rows):
    def line(r, bold_best=True):
        vals = [round(r[k], 2) for k in ["ae", "vae_kl", "diffusion"]]  # ties at 2 decimals are all bold
        cells = [f"{v:.2f}".lstrip("0") for v in vals]
        if bold_best:
            best = max(vals)
            cells = [f"\\textbf{{{c}}}" if v == best else c for c, v in zip(cells, vals)]
        return f"{r['category'].replace('_', ' ')} & " + " & ".join(cells) + " \\\\"

    per_cat = [r for r in rows if "kind" in r]
    means = [r for r in rows if "kind" not in r]
    return "\n".join(
        ["% Made by: python -m src.mvtec.overall_table",
         "\\begin{tabular}{lccc}", "\\toprule",
         "Category & AE & VAE KL & Diffusion ($t{=}50$) \\\\", "\\midrule"]
        + [line(r) for r in per_cat if r["kind"] == "texture"] + ["\\midrule"]
        + [line(r) for r in per_cat if r["kind"] == "object"] + ["\\midrule"]
        + [line(r) for r in means] + ["\\bottomrule", "\\end{tabular}", ""])


def main():
    per_cat = [category_row(c) for c in TEXTURES + OBJECTS]
    rows = per_cat + [summary([r for r in per_cat if r["kind"] == "texture"], f"Textures ({len(TEXTURES)})"),
                      summary([r for r in per_cat if r["kind"] == "object"], f"Objects ({len(OBJECTS)})"),
                      summary(per_cat, f"All {len(per_cat)}")]
    write_csv(rows, paths.RESULTS_DIR / "mvtec" / "data" / "overall_table.csv")
    tex = paths.RESULTS_DIR / "mvtec" / "overall_table.tex"
    tex.write_text(latex(rows))

    print(f"image AUROC, mean of seeds {SEEDS}; AE latent {LATENT}, diffusion t = {NOISE}")
    print(f"{'':16}{'AE':>12}{'VAE KL':>8}{'Diffusion':>14}{'normal MSE AE':>15}{'diffusion':>11}")
    for r in rows:
        if r is rows[len(per_cat)]:
            print()
        ae = f"{r['ae']:.2f}" + (f" ({r['ae_score']})" if "ae_score" in r else "")
        dm = f"{r['diffusion']:.2f}" + (f" ({r['diffusion_score']})" if "diffusion_score" in r else "")
        print(f"{r['category']:16}{ae:>12}{r['vae_kl']:>8.2f}{dm:>14}"
              f"{r['ae_normal_mse']:>15.5f}{r['diffusion_normal_mse']:>11.5f}")
    better_recon = sum(r["diffusion_normal_mse"] < r["ae_normal_mse"] for r in per_cat)
    ties_or_wins = sum(round(r["diffusion"], 2) >= round(r["ae"], 2) for r in per_cat)
    print(f"\ndiffusion reconstructs normal images better than the AE in {better_recon} of {len(per_cat)} categories")
    print(f"diffusion beats or ties the AE (to 2 decimals) in {ties_or_wins} of {len(per_cat)} categories")
    print(f"saved {tex}")


if __name__ == "__main__":
    main()
