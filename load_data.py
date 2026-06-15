import pandas as pd
import os

COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]


def load_raw_train(path: str = "DATA/raw/KDDTrain+.txt") -> pd.DataFrame:
    """
    Loads the NSL-KDD training split from disk.

    Args:
        path: path to KDDTrain+.txt

    Returns:
        DataFrame with all 42 columns.

    Raises:
        FileNotFoundError with download instructions if file is missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html\n"
            f"and place KDDTrain+.txt inside DATA/raw/"
        )
    return pd.read_csv(path, names=COLUMNS, header=None)


def load_raw_test(path: str = "DATA/raw/KDDTest+.txt") -> pd.DataFrame:
    """
    Loads the NSL-KDD test split from disk.

    Args:
        path: path to KDDTest+.txt

    Returns:
        DataFrame with all 42 columns.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html\n"
            f"and place KDDTest+.txt inside DATA/raw/"
        )
    return pd.read_csv(path, names=COLUMNS, header=None)


if __name__ == "__main__":
    df = load_raw_train()
    print(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
    print(f"Attack rate: {(df['label'] != 'normal').mean()*100:.1f}%")
