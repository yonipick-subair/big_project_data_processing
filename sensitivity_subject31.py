from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

files = ["features.csv", "features_fixed.csv"]

for file in files:

    df = pd.read_csv(ROOT / file)

    df_without31 = df[df["Subject"] != "Subject31"]

    print(file)
    print("Before:", df.shape)
    print("After:", df_without31.shape)

    assert df_without31.shape == (70, 10)
    assert df_without31["Subject"].nunique() == 35

    df_without31.to_csv(
        ROOT / ("without31_" + file),
        index=False
    )