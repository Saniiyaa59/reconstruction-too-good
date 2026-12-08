"""Cell AUROC per defect type: AE error, VAE error and VAE KL maps (latent 1024).

The cell AUROC in the main CSVs (scoring.py) pools every defect type of a category, so it
is dominated by detail-adding defects. This splits it by type. Each map is averaged to the
8x8 latent grid (as in scoring.to_cells); a cell is defective if any of its pixels is.

    with_normal : cells of that type's images + all normal test images' cells
    within      : cells of that type's images only (does the defect outrank the rest
                  of its own image?)

The "all" row uses every defective image and matches cell_auroc in results/mvtec/vae.

    python -m src.mvtec.cell_auroc_by_type --category tile
"""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import paths
from src.common.evaluate import write_csv
from src.common.train import load_run
from src.mvtec import data
from src.mvtec.scoring import model_scores, to_cells


def main(category, size, seeds):
    splits = data.load_splits(category, size)
    cell_masks = to_cells(splits["masks"].astype(float)) > 0
    normal = splits["defect"] == "good"
    types = [t for t in dict.fromkeys(splits["defect"]) if t != "good"] + ["all"]
    rows = []
    for beta, name in [(0, "AE"), (1, "VAE")]:
        for seed in seeds:
            run = f"mvtec_{category}_{size}_b{beta}_z1024_seed{seed}"
            if not (paths.RUNS_DIR / run / "model.pt").exists():
                print("missing", run)
                continue
            model, _ = load_run(run)
            _, maps = model_scores(model, splits["X_test"], size)
            for label, key in [("error", "max")] + ([("KL", "kl_max")] if beta else []):
                cells = to_cells(maps[key])
                for t in types:
                    idx = ~normal if t == "all" else splits["defect"] == t
                    both = idx | normal
                    rows.append({"category": category, "map": f"{name} {label}", "seed": seed, "defect": t,
                                 "n": int(idx.sum()),
                                 "with_normal": roc_auc_score(cell_masks[both].ravel(), cells[both].ravel()),
                                 "within": roc_auc_score(cell_masks[idx].ravel(), cells[idx].ravel())})
    write_csv(rows, paths.RESULTS_DIR / "mvtec" / "data" / f"cell_auroc_by_type_{category}.csv")

    labels = list(dict.fromkeys(r["map"] for r in rows))
    print(f"\n{category}: cell AUROC with normal images, mean over seeds")
    print(f"{'defect (n)':28}" + "".join(f"{l:>11}" for l in labels))
    for t in types:
        n = next(r["n"] for r in rows if r["defect"] == t)
        vals = [np.mean([r["with_normal"] for r in rows if r["map"] == l and r["defect"] == t]) for l in labels]
        print(f"{f'{t} ({n})':28}" + "".join(f"{v:>11.2f}" for v in vals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", default="tile")
    parser.add_argument("--size", type=int, default=data.SIZE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    main(args.category, args.size, args.seeds)
