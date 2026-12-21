import numpy as np
import pandas as pd


def split_df_by_label_change(df: pd.DataFrame) -> list:
    label_series = df.iloc[:, -1]
    change_points = label_series.ne(label_series.shift()).cumsum()

    # 用变化段编号分组
    split_dfs = [group for _, group in df.groupby(change_points)]
    return split_dfs



def print_label_stats(labels: np.ndarray, label_map):
    labels = labels.flatten()
    unique, counts = np.unique(labels, return_counts=True)

    print(f"Sample Number: {len(labels)}")
    print("Label Info:")
    for label, count in zip(unique, counts):
        print(f" {int(label)} :  {label_map.get(label)}: {count} 个")

