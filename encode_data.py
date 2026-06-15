import pandas as pd

NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]


def preprocess_and_encode(df: pd.DataFrame):
    """
    Prepares raw NSL-KDD data for model training or evaluation.

    Changes from v1:
        - Feature list is now explicit and ordered (not select_dtypes).
          This prevents silent column-order mismatches between training
          and inference, which caused Logistic Regression to always
          predict NORMAL in v1.
        - label whitespace is stripped before comparison.

    Args:
        df: raw DataFrame returned by load_data.py

    Returns:
        X: DataFrame of shape (n_samples, 38) — numeric features only
        y: Series of binary labels  0 = normal, 1 = attack
    """
    if "difficulty" in df.columns:
        df = df.drop("difficulty", axis=1)

    y = df["label"].str.strip().apply(lambda x: 0 if x == "normal" else 1)
    X = df[NUMERIC_FEATURES].copy()

    return X, y


if __name__ == "__main__":
    from load_data import load_raw_train
    X, y = preprocess_and_encode(load_raw_train())
    print(f"Features : {X.shape[1]}  |  Samples: {X.shape[0]}")
    print(f"Attack % : {y.mean()*100:.1f}%")
