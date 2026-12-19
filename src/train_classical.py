import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

try:
    from src.preprocessing import DEFAULT_ORI_PREFIX
    from src.windowing import SEED, TRAIN_STRIDE
    from src.metrics import REPO_ROOT, save_benchmark, summarize_results
    from src.baselines import PLOTS_DIR, evaluate_predictor, fit_pdr, load_split, plot_paths, predict_pdr, print_table
    from src.features import FEATURE_NAMES, add_features, rotate_xy
except ModuleNotFoundError:
    from preprocessing import DEFAULT_ORI_PREFIX
    from windowing import SEED, TRAIN_STRIDE
    from metrics import REPO_ROOT, save_benchmark, summarize_results
    from baselines import PLOTS_DIR, evaluate_predictor, fit_pdr, load_split, plot_paths, predict_pdr, print_table
    from features import FEATURE_NAMES, add_features, rotate_xy


RF_TREES = 300
RF_GRID = [{"min_samples_leaf": leaf, "max_features": feat} for leaf in (1, 5, 20) for feat in (0.33, 1.0)]
XGB_MAX_TREES = 3000
XGB_EARLY_STOP = 100
XGB_GRID = [{"max_depth": depth, "learning_rate": lr} for depth in (4, 6, 8) for lr in (0.03, 0.1)]
TOP_FEATURES = 15
MODEL_COLORS = {"pdr": "#257de0", "random_forest": "#f47230", "xgboost": "#00b894"}


def stack(walks: list[dict], key: str) -> np.ndarray:
    return np.concatenate([w[key] for w in walks])


def make_model(kind: str, params: dict):
    if kind == "random_forest":
        return RandomForestRegressor(n_estimators=RF_TREES, n_jobs=-1, random_state=SEED, **params)
    return XGBRegressor(n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED, **params)


def tune(kind: str, grid: list[dict], X_tr, Y_tr, X_va, Y_va):
    """Fit every setting on train and keep the one with the lowest mean window error on val."""
    best = None
    for params in grid:
        t0 = time.time()
        model = make_model(kind, params)
        if kind == "xgboost":
            model.fit(X_tr, Y_tr, eval_set=[(X_va, Y_va)], verbose=False)
            params = {**params, "n_estimators": int(model.best_iteration) + 1}
        else:
            model.fit(X_tr, Y_tr)
        err = float(np.linalg.norm(model.predict(X_va) - Y_va, axis=1).mean())
        print(f"  {kind:13s} {params}  val window err {err:.4f} m  ({time.time() - t0:.0f} s)")
        if best is None or err < best[2]:
            best = (model, params, err)
    return best


def predictor(model):
    return lambda w: rotate_xy(model.predict(w["features"]), w["angles"])


def plot_importance(models: dict, ori_prefix: str) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6))
    for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
        imp = model.feature_importances_ / model.feature_importances_.sum()
        order = np.argsort(imp)[-TOP_FEATURES:]
        ax.barh([FEATURE_NAMES[i] for i in order], imp[order], color=MODEL_COLORS[name], height=0.7)
        ax.set_title(f"{name}: top {TOP_FEATURES} features", fontsize=11)
        ax.set_xlabel("Share of total importance")
        ax.grid(True, axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / f"06_feature_importance_{ori_prefix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out.relative_to(REPO_ROOT)}")


def run_classical(ori_prefix: str = DEFAULT_ORI_PREFIX, save: bool = True, plot: bool = True) -> dict:
    train = load_split("train", ori_prefix, stride=TRAIN_STRIDE)
    pdr_params = fit_pdr(train)
    add_features(train, pdr_params["prominence"])
    evals = {s: add_features(load_split(s, ori_prefix), pdr_params["prominence"]) for s in ("val", "test")}

    X_tr, Y_tr = stack(train, "features"), stack(train, "y_frame")
    X_va, Y_va = stack(evals["val"], "features"), stack(evals["val"], "y_frame")
    print(f"\n[{ori_prefix}] train {X_tr.shape}, val {X_va.shape}, test {stack(evals['test'], 'features').shape}")

    models, chosen = {}, {}
    for kind, grid in (("random_forest", RF_GRID), ("xgboost", XGB_GRID)):
        model, params, err = tune(kind, grid, X_tr, Y_tr, X_va, Y_va)
        models[kind] = model
        chosen[kind] = {**params, "val_window_err_m": round(err, 4), "n_features": len(FEATURE_NAMES)}

    results = {}
    for split, walks in evals.items():
        per_walk = {"pdr": evaluate_predictor(lambda w: predict_pdr(w, **pdr_params), walks)}
        summaries = {"pdr": summarize_results(per_walk["pdr"])}
        for kind, model in models.items():
            per_walk[kind] = evaluate_predictor(predictor(model), walks)
            summaries[kind] = summarize_results(per_walk[kind])
            summaries[kind].update({"split": split, "ori_prefix": ori_prefix, "fitted_on_train": chosen[kind],
                                    "tuned_on": "val"})
            if save:
                save_benchmark(f"{kind}_{ori_prefix}_{split}", summaries[kind])
        print_table(summaries, f"Classical ML on {split} ({len(walks)} walks, ori_prefix='{ori_prefix}')")
        results[split] = summaries
        if plot and split == "test":
            plot_paths(per_walk, pick_by="xgboost",
                       styles={name: (MODEL_COLORS[name], "-") for name in ("pdr", "random_forest", "xgboost")},
                       title=f"PDR vs. RF vs. XGBoost, typical test walk per placement ({ori_prefix})",
                       out_name=f"07_classical_test_{ori_prefix}.png")
    if plot:
        plot_importance(models, ori_prefix)
    return results


if __name__ == "__main__":
    prefixes = sys.argv[1:] or ["rv", "ori"]
    for prefix in prefixes:
        run_classical(prefix)
