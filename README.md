# LSTM-Based Forecasting of Power Demand and Dynamic Pricing in Norway

## Overview
This project implements PyTorch LSTM (Long Short-Term Memory) neural networks to forecast:
- **Hourly electricity demand**
- **Hourly dynamic pricing**

The models use smart meter data from Norwegian households and incorporate temporal and environmental features such as:
- Hour of day, day of week, and weekend indicator
- Temperature
- Lagged demand and rolling statistics

The goal is to support energy providers with accurate short-term forecasts for better grid stability and pricing strategies.

---

## Verified Results

| Forecasting Task | R² Score | MAE |
| :--- | :--- | :--- |
| **Power Demand Model** | `0.7985` | `0.4781 kWh` |
| **Dynamic Energy Pricing Model** | `0.8865` | `0.0330 NOK/kWh` |

The models capture daily and weekly cycles as well as regional variations in electricity demand and dynamic pricing.

---

## Dataset
The dataset is sourced from the **iFlex Dynamic Pricing Experiment in Norway** and contains hourly electricity consumption, dynamic pricing, temperature, and user IDs from three regions: **Oslo**, **Bergen**, and **Stavanger**.

- Download from Zenodo: https://zenodo.org/records/8248802

---

## Feature Engineering & Model Architecture
- **Time-based features:** Hour, day, weekend indicator, sine/cosine cyclical transformations
- **Lag features:** 1h, 3h, 24h, 168h
- **Rolling statistics:** Mean and standard deviation over multiple windows
- **Interaction features:** Temperature × hour
- **Model:** Multi-layer PyTorch LSTM with dropout and dense layers
- **Training:** 80/20 temporal train-test split, Mean Squared Error (MSE) loss, Adam optimizer
- **Forecasting:** Recursive 24-hour ahead predictions

---

## Repository Contents
- `adml.ipynb` — Complete end-to-end Jupyter Notebook covering preprocessing, feature engineering, LSTM training, recursive 24-hour forecasting, and evaluation
- `adml_report (2).pdf` — Full technical project report and experimental analysis

---

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/VenkataVishnuVardhanReddy/Energy-Demand-and-Price-Prediction.git
cd Energy-Demand-and-Price-Prediction
```

### 2. Install Python dependencies
```bash
pip install torch scikit-learn pandas numpy matplotlib jupyter
```

### 3. Download the dataset and run the notebook
1. Download the iFlex dataset from [Zenodo (Record 8248802)](https://zenodo.org/records/8248802).
2. Open and run `adml.ipynb` in Jupyter:
```bash
jupyter notebook adml.ipynb
```
3. Refer to `adml_report (2).pdf` for full methodology details and experimental results.
