"""Run the whole pipeline: structure ML -> model comparison -> ablation -> |dpH/dT| model check -> delta learning.

    uv run main.py                       # everything (the ML stage runs all five models; GPR / SVR SHAP take minutes)
    uv run main.py ml compare            # selected stages: ml, compare, ablation, simulation, delta
    uv run main.py ml --models xgboost   # only some models in the ml / ablation stages
    uv run main.py delta                 # replots from the cache if there is one; --recompute after changing the analysis

Inputs: data/.  Outputs: results/ml/<model>/, results/ml/{comparison,ablation}/, results/simulation/, results/delta_learning/.
"""
import argparse
import logging
import warnings

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

from rdkit.rdBase import DisableLog
from tqdm import tqdm

from buffer_ml import ablation, compare, delta_learning, ml, simulation
from buffer_ml.config import MODELS, RESULTS
from buffer_ml.plots import plot_style

DisableLog("rdApp.*")
for name in ("shap", "matplotlib.font_manager"):   # background-sample and missing-font notices
    logging.getLogger(name).setLevel(logging.ERROR)
STAGES = ["ml", "compare", "ablation", "simulation", "delta"]


def stage_ml(models, recompute):
    rmse = {m: ml.run(m) for m in tqdm(models, desc="ml", leave=False)}
    tqdm.write(f"{'model':<14}{'train RMSE':>12}{'test RMSE':>11}   (pKa, dH vector in SD units)")
    for m, r in rmse.items():
        tqdm.write(f"{m:<14}{r['train']:>12.3f}{r['test']:>11.3f}")


STAGE_FUNCS = {"ml": stage_ml, "compare": lambda models, recompute: compare.run(),
               "ablation": lambda models, recompute: ablation.run(models),
               "simulation": lambda models, recompute: simulation.run(),
               "delta": lambda models, recompute: delta_learning.run(recompute)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", choices=STAGES, metavar="stage", help=f"any of {STAGES} (default: all)")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS, help="models of the ml / ablation stages")
    parser.add_argument("--recompute", action="store_true",
                        help="delta stage: ignore the cache (results/delta_learning/cache.pkl) and recompute")
    args = parser.parse_args()
    plot_style()
    for stage in tqdm([s for s in STAGES if s in (args.stages or STAGES)], desc="pipeline"):
        STAGE_FUNCS[stage](args.models, args.recompute)
    print(f"Results in {RESULTS}/")


if __name__ == "__main__":
    main()
