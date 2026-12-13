from pathlib import Path
import numpy as np
import pandas as pd

from ari.preprocess import find_recordings, preprocess
from ari.features import compute_iaf, compute_features
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
recordings = find_recordings(DATA_DIR)
print("Number of subjects:", len(recordings))
print(recordings.keys())

rows = []
rows_fixed = []

for subject in recordings:

    ep_rest, q_rest = preprocess(recordings[subject]["rest"])
    ep_task, q_task = preprocess(recordings[subject]["task"])

    iaf = compute_iaf(ep_rest)

    features_rest = compute_features(ep_rest, iaf)
    features_task = compute_features(ep_task, iaf)
    fixed_rest = compute_features(ep_rest, None)
    fixed_task = compute_features(ep_task, None)

    rows.append({
        "Subject": subject,
        "condition": "rest",
        **features_rest,
        "n_epochs_kept": q_rest["n_epochs_kept"]
    })

    rows.append({
        "Subject": subject,
        "condition": "task",
        **features_task,
        "n_epochs_kept": q_task["n_epochs_kept"]
    })

    print(subject, "done")
    rows_fixed.append({
        "Subject": subject,
        "condition": "rest",
        **fixed_rest,
        "n_epochs_kept": q_rest["n_epochs_kept"]
    })

    rows_fixed.append({
        "Subject": subject,
        "condition": "task",
        **fixed_task,
        "n_epochs_kept": q_task["n_epochs_kept"]
    })    

df = pd.DataFrame(rows)

print(df)
print(df.shape)

info = pd.read_csv(DATA_DIR / "subject-info.csv")

info = info.rename(columns={
    "Number of subtractions": "n_subtractions",
    "Count quality": "count_quality"
})

features = df.merge(
    info[["Subject", "n_subtractions", "count_quality"]],
    on="Subject",
    how="left",
    validate="many_to_one"
)

print(features.shape)
print(features.isna().sum())
features_fixed = pd.DataFrame(rows_fixed)

features_fixed = features_fixed.merge(
    info[["Subject", "n_subtractions", "count_quality"]],
    on="Subject",
    how="left",
    validate="many_to_one"
)

assert features_fixed.shape == (72, 10)
assert not features_fixed.duplicated(["Subject", "condition"]).any()
assert not features_fixed.drop(columns="iaf").isna().any().any()

features_fixed.to_csv(ROOT / "features_fixed.csv", index=False)

print("features_fixed.csv saved successfully")
print(features_fixed.shape)

assert features.shape == (72, 10)
assert features["Subject"].nunique() == 36
assert not features.isna().any().any()
assert not features.duplicated(["Subject", "condition"]).any()

features.to_csv(ROOT / "features.csv", index=False)

print("features.csv saved successfully")