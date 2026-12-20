"""Небольшой перебор гиперпараметров моделей на признаках (только CV5 на train)."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import run_cv as R

GRID = {
    "lr_C0.03": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.03, max_iter=2000)),
    "lr_C0.3": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
    "lr_C1": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "rf_leaf10": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(500, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=0)),
    "rf_leaf20": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(500, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=0)),
    "gb_d2": lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=2, subsample=0.8, min_samples_leaf=10, random_state=0)),
    "gb_d2_n150": lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=150, learning_rate=0.03, max_depth=2, subsample=0.8, min_samples_leaf=20, random_state=0)),
    "gb_d4_n200": lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=4, subsample=0.8, min_samples_leaf=20, random_state=0)),
}

if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(GRID)
    t, d = R.prepare(False, ("feat",))
    orig = R.make_model
    for name in names:
        R.make_model = lambda kind, name=name: GRID[name]()
        R.EXPS[name] = {"model": name.split("_")[0], "tune": name}
        R.run(name, t, d)
    R.make_model = orig
