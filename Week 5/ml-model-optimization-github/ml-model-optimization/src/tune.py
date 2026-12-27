"""Hyperparameter tuning runner using Hyperopt (TPE)."""
import json
import numpy as np
import yaml
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from sklearn.model_selection import StratifiedKFold, cross_val_score

from data import load_data
from model import build_pipeline


def main():
    with open("configs/search_space.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["experiment"]["seed"]
    cv = StratifiedKFold(
        n_splits=cfg["experiment"]["cv_folds"], shuffle=True, random_state=seed
    )
    scoring = cfg["experiment"]["scoring"]
    X_train, _, y_train, _ = load_data(
        test_size=cfg["experiment"]["test_size"], seed=seed
    )

    xgb_cfg = cfg["xgboost"]
    space = {
        "n_estimators": hp.quniform(
            "n_estimators",
            xgb_cfg["n_estimators"]["low"],
            xgb_cfg["n_estimators"]["high"],
            xgb_cfg["n_estimators"]["step"],
        ),
        "learning_rate": hp.loguniform(
            "learning_rate",
            np.log(xgb_cfg["learning_rate"]["low"]),
            np.log(xgb_cfg["learning_rate"]["high"]),
        ),
        "max_depth": hp.quniform(
            "max_depth",
            xgb_cfg["max_depth"]["low"],
            xgb_cfg["max_depth"]["high"],
            xgb_cfg["max_depth"]["step"],
        ),
        "min_child_weight": hp.loguniform(
            "min_child_weight",
            np.log(xgb_cfg["min_child_weight"]["low"]),
            np.log(xgb_cfg["min_child_weight"]["high"]),
        ),
        "subsample": hp.uniform(
            "subsample", xgb_cfg["subsample"]["low"], xgb_cfg["subsample"]["high"]
        ),
        "colsample_bytree": hp.uniform(
            "colsample_bytree",
            xgb_cfg["colsample_bytree"]["low"],
            xgb_cfg["colsample_bytree"]["high"],
        ),
        "reg_lambda": hp.loguniform(
            "reg_lambda",
            np.log(xgb_cfg["reg_lambda"]["low"]),
            np.log(xgb_cfg["reg_lambda"]["high"]),
        ),
    }

    def objective(params):
        clf = build_pipeline(params, seed=seed)
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring=scoring)
        return {"loss": -scores.mean(), "status": STATUS_OK, "std": scores.std()}

    trials = Trials()
    best = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=cfg["experiment"]["max_evals"],
        trials=trials,
        rstate=np.random.default_rng(seed),
    )

    with open("best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("Tuning complete. Best parameters saved to best_params.json:", best)


if __name__ == "__main__":
    main()
