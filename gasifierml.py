import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import joblib

df = pd.read_csv("gasifier_823pts_CORRECTED.csv")

input_cols  = ['Air_Flow_kg_s','Steam_Flow_kg_s','Moisture_fraction','T_reduction_K',
               'ER','SBR','T_norm','ER_x_T','SBR_x_T']
output_cols = ['H2','CO','CO2','N2','H2O','LHV_MJ_Nm3','H2_CO_ratio','SQI','CGE_pct']

X = df[input_cols].values
y = df[output_cols].values   # y is a 2D array — 9 columns, all predicted at once

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ONE model, predicts all 9 outputs together
model = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

pred = model.predict(X_test)
for j, col in enumerate(output_cols):
    print(col, "R2 =", round(r2_score(y_test[:, j], pred[:, j]), 4))

joblib.dump(model, "gasifier_single_rf_model.pkl")
joblib.dump(scaler, "input_scaler.pkl")