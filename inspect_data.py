import pandas as pd
df = pd.read_csv("data/creditcard.csv")
print(df.shape)
print(df["Class"].value_counts(), df["Class"].mean())
print(df["Time"].is_monotonic_increasing, df["Time"].min(), df["Time"].max())
print(df.isna().sum().sum(), df.duplicated().sum())
print(df["Amount"].describe())
