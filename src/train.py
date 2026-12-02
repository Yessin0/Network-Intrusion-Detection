import time
import joblib
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.data import ROOT, SEED, load_raw, split, kmeans_undersample
from src.features import build_pipeline, numeric_columns

N_TARGET = None          # None = no undersampling (baseline)
UNDERSAMPLE_CLASS = 0    # 0 = normal, 1 = attack


def maybe_undersample(pipe, X_train, y_train, class_label=0, n_keep=None):
    """Return (X_train, y_train), reduced with K-means if n_keep is set."""
    if n_keep is None:
        return X_train, y_train
    pre = Pipeline(pipe.steps[:-1])              # features + prep, without the model
    Xt = pre.fit_transform(X_train)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    keep = kmeans_undersample(Xt, y_train.to_numpy(), class_label=class_label, n_keep=n_keep)
    return X_train.iloc[keep], y_train.iloc[keep]


def main():
    X_train, X_test, y_train, y_test = split(load_raw())
    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED),
                          numeric_columns(X_train))
    X_fit, y_fit = maybe_undersample(pipe, X_train, y_train,
                                     class_label=UNDERSAMPLE_CLASS, n_keep=N_TARGET)

    mlflow.set_experiment("unsw-nb15-baselines")
    with mlflow.start_run(run_name="logreg-slice"):
        t0 = time.time()
        pipe.fit(X_fit, y_fit)
        fit_s = time.time() - t0

        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        mlflow.log_params({"model": "LogisticRegression",
                           "undersample_n_keep": N_TARGET,
                           "undersample_class": UNDERSAMPLE_CLASS,
                           "n_train": len(X_fit)})
        mlflow.log_metrics({"f1": f1_score(y_test, pred),
                            "recall": recall_score(y_test, pred),
                            "roc_auc": roc_auc_score(y_test, proba),
                            "fit_seconds": fit_s})
        joblib.dump(pipe, ROOT / "models" / "pipeline.joblib")


if __name__ == "__main__":
    main()