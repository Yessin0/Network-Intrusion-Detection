import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAT = ["proto", "service", "state"]
SKEWED = ["dur", "rate", "spkts", "dpkts", "sbytes", "dbytes", "sload", "dload",
          "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "trans_depth",
          "response_body_len", "bytes_ratio", "pkts_ratio", "bytes_per_pkt"]

def add_features(X):
    X = X.copy()
    X["bytes_ratio"] = X["sbytes"] / (X["dbytes"] + 1)
    X["pkts_ratio"] = X["spkts"] / (X["dpkts"] + 1)
    X["bytes_per_pkt"] = (X["sbytes"] + X["dbytes"]) / (X["spkts"] + X["dpkts"])
    X["ttl_diff"] = X["sttl"] - X["dttl"]      # can be negative: not log-transformed
    return X

def numeric_columns(X):
    return [c for c in add_features(X).columns if c not in CAT]

def build_pipeline(model, num_cols):
    skewed = [c for c in SKEWED if c in num_cols]
    other = [c for c in num_cols if c not in skewed]
    prep = ColumnTransformer([
        ("skewed", Pipeline([("log", FunctionTransformer(np.log1p)),
                             ("scale", StandardScaler())]), skewed),
        ("num", StandardScaler(), other),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("model", model)])