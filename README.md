# Updraft Gasifier DWSIM-ML

**Steady-state multi-zone counter-current Updraft Biomass Gasifier simulation in DWSIM coupled with a Random Forest machine learning surrogate model.**

---

## What This Project Does

This project builds a **machine learning surrogate model** for an updraft biomass gasifier simulated in DWSIM. The trained model predicts syngas composition and performance metrics **instantly** from four operating inputs — without running DWSIM.

- **Simulation tool:** DWSIM (Gibbs Reactor, IPOPT solver)
- **Data generation:** Latin Hypercube Sampling via IronPython scripting
- **ML model:** Single Random Forest Regressor (scikit-learn)
- **Dataset:** 726 clean simulation points
- **Average R²:** 0.952 across 9 output targets

---

## Model Performance

| Output | R² |
|--------|-----|
| H2 (mol frac) | 0.961 |
| CO (mol frac) | 0.970 |
| CO2 (mol frac) | 0.956 |
| N2 (mol frac) | 0.980 |
| H2O (mol frac) | 0.894 |
| LHV (MJ/Nm³) | 0.989 |
| H2/CO Ratio | 0.901 |
| SQI | 0.962 |
| CGE (%) | 0.981 |
| **Average** | **0.955** |

---

## Files in This Repository

| File | Description |
|------|-------------|
| `Updraft__Gasifier.dwxmz` | DWSIM simulation flowsheet |
| `gasifier_700+pts.csv` | 726 clean simulation data points |
| `gasifier_MLmodel.pkl` | Trained Random Forest model |
| `input_scaler.pkl` | StandardScaler for input features |
| `gasifierml.py` | Python script to train and evaluate the model |

---

## Inputs & Outputs

### Inputs (9 features)
| Feature | Description | Range |
|---------|-------------|-------|
| `Air_Flow_kg_s` | Air flow rate | 0.005–0.011 kg/s |
| `Steam_Flow_kg_s` | Steam injection rate | 0.00001–0.002 kg/s |
| `Moisture_fraction` | Biomass moisture content | 0.10–0.25 |
| `T_reduction_K` | Reduction zone temperature | 973–1473 K |
| `ER` | Equivalence Ratio *(derived)* | — |
| `SBR` | Steam-to-Biomass Ratio *(derived)* | — |
| `T_norm` | Normalised temperature *(derived)* | — |
| `ER_x_T` | ER × Temperature interaction *(derived)* | — |
| `SBR_x_T` | SBR × Temperature interaction *(derived)* | — |

### Outputs (9 targets)
`H2`, `CO`, `CO2`, `N2`, `H2O`, `LHV_MJ_Nm3`, `H2_CO_ratio`, `SQI`, `CGE_pct`

---

## Quick Start

```bash
pip install pandas numpy scikit-learn matplotlib joblib
python gasifierml.py
```

---

## DWSIM Simulation Setup

The flowsheet contains:
- **Heater** → **Drying Zone** (Component Separator) → **Pyrolysis Zone** (Conversion Reactor) → **Reduction/Combustion Zones** (Gibbs Reactor) → **MIX-1** → **MIX-2** → **SYN-GAS**

> ⚠️ **Critical:** In the Gibbs reactor settings, **"Initialize from Previous Solution" must be UNCHECKED** to ensure the solver finds the true thermodynamic equilibrium for each run.

---

## Key Findings

- **Equivalence Ratio (ER)** is the dominant predictor — governs the oxidation-reduction balance
- **Air Flow Rate** is second most important
- **Temperature** contributes only ~8% directly — its effect is captured through ER×T and SBR×T interaction terms
- Unchecking "Initialize from Previous Solution" was the single most impactful data quality fix

---

## Tech Stack

`DWSIM` · `Python 3` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `joblib`

---

## License

MIT License — free to use with attribution.
