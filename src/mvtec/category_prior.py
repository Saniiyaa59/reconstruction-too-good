"""Score a VAE's KL against each category's own normal codes instead of the shared prior.

The VAE's KL compares an image's code q(z|x) = N(mu, sigma^2) to the prior N(0, I). For the
pooled model that prior is shared by all 15 categories, so "typical" means typical for
any category. Here, with no training, each category gets its own reference:

    fit       : encode that category's training normals; per latent unit, the reference
                mean is the mean of mu and the variance is var(mu) + mean(sigma^2)
                (a Gaussian fit to the aggregate posterior of that category's normals)
    score     : KL(q(z|x) || reference) per unit, summed over each 8x8 cell's channels,
                max over cells (the same form as kl_max)

Scored for the pooled VAE ("pooled + category ref") and, as a control for the fitting
itself, for the per-category VAE ("per-cat + category ref"), next to both models' usual
prior KL. AUROC overall and per defect type, against the category's normal test images.
Writes results/mvtec/data/category_prior.csv.

    python -m src.mvtec.category_prior --seeds 0
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.common import paths
from src.common.evaluate import write_csv
from src.common.train import load_run
from src.mvtec import data

CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
              "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


@torch.no_grad()
def encode(model, X, batch_size=64):
    mus, logvars = zip(*(model.encode(b) for b in torch.tensor(X).split(batch_size)))
    return torch.cat(mus), torch.cat(logvars)


def kl_max(model, mu, logvar, ref_mu, ref_var):
    """Max over 8x8 cells of KL(N(mu, exp(logvar)) || N(ref_mu, ref_var)), summed over each cell's channels."""
    var = logvar.exp()
    kl = 0.5 * (torch.log(ref_var) - logvar + (var + (mu - ref_mu) ** 2) / ref_var - 1)
    return kl.view(-1, model.latent_channels, model.grid, model.grid).sum(dim=1).amax(dim=(1, 2)).numpy()


def aurocs(scores, defect):
    normal = defect == "good"
    out = {"all": roc_auc_score(~normal, scores)}
    for t in dict.fromkeys(defect[~normal]):
        idx = normal | (defect == t)
        out[t] = roc_auc_score(defect[idx] != "good", scores[idx])
    return out


def main(size, seeds):
    rows = []
    for seed in seeds:
        models = {"pooled": f"mvtec_all_{size}_b1_z1024_seed{seed}"}
        for name, run in models.items():
            if not (paths.RUNS_DIR / run / "model.pt").exists():
                print("missing", run)
        pooled = load_run(models["pooled"])[0] if (paths.RUNS_DIR / models["pooled"] / "model.pt").exists() else None
        for c in CATEGORIES:
            s = data.load_splits(c, size)
            per_cat_run = f"mvtec_{c}_{size}_b1_z1024_seed{seed}"
            per_cat = load_run(per_cat_run)[0] if (paths.RUNS_DIR / per_cat_run / "model.pt").exists() else None
            for name, model in [("pooled", pooled), ("per-cat", per_cat)]:
                if model is None:
                    continue
                mu_tr, lv_tr = encode(model, s["X_train"])
                ref_mu, ref_var = mu_tr.mean(0), mu_tr.var(0) + lv_tr.exp().mean(0)
                mu, lv = encode(model, s["X_test"])
                zero, one = torch.zeros_like(ref_mu), torch.ones_like(ref_var)
                for label, score in [(f"{name} prior KL", kl_max(model, mu, lv, zero, one)),
                                     (f"{name} + category ref", kl_max(model, mu, lv, ref_mu, ref_var))]:
                    for t, a in aurocs(score, s["defect"]).items():
                        rows.append({"category": c, "seed": seed, "score": label, "defect": t, "auroc": a})
            print(c, "seed", seed, "done", flush=True)
    write_csv(rows, paths.RESULTS_DIR / "mvtec" / "data" / "category_prior.csv")

    labels = list(dict.fromkeys(r["score"] for r in rows))
    def mean(label, c=None, t="all"):
        v = [r["auroc"] for r in rows if r["score"] == label and r["defect"] == t and (c is None or r["category"] == c)]
        return np.mean(v) if v else float("nan")
    print(f"\nimage AUROC (mean over seeds {seeds})")
    print(f"{'':26}" + "".join(f"{l:>24}" for l in labels))
    for c in CATEGORIES:
        print(f"{c:26}" + "".join(f"{mean(l, c):>24.2f}" for l in labels))
    print(f"{'mean':26}" + "".join(f"{np.mean([mean(l, c) for c in CATEGORIES]):>24.2f}" for l in labels))
    for c, t in [("tile", "gray_stroke"), ("tile", "glue_strip"), ("cable", "missing_cable"), ("cable", "missing_wire")]:
        print(f"{c + ' ' + t:26}" + "".join(f"{mean(l, c, t):>24.2f}" for l in labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=data.SIZE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    main(args.size, args.seeds)
