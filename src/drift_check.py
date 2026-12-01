"""Does drift track time, and do the drifting features matter to the model?"""
import joblib
import pandas as pd

from src.data_pipeline import FEATURES, load_data, temporal_split
from src.drift import drift_table

train, val, test = temporal_split(load_data())

# 1) Do features trend with time inside the training period?
corr = train[FEATURES].corrwith(train["Time"], method="spearman").abs().sort_values(ascending=False)
print("Top |Spearman correlation with Time| (train):")
print(corr.head(6).round(3).to_string())

# 2) Do the drifting features carry model importance?
model = joblib.load("artifacts/model.joblib")
imp = pd.Series(model.booster_.feature_importance("gain"), index=model.booster_.feature_name())
ref = pd.read_csv("artifacts/reference_train.csv")
t = drift_table(ref, test).set_index("feature")
t["gain_share"] = (imp / imp.sum()).reindex(t.index)
print("\nTest vs train, with each feature's share of model importance:")
print(t.sort_values("psi", ascending=False).head(8).round(3).to_string())
print("\nTotal importance share of ALERT features:",
      round(float(t.loc[t.status == "ALERT", "gain_share"].sum()), 3))