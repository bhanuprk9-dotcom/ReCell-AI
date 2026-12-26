
# Intelligent Battery Health Forecasting & Second - Life Readiness System

An ANN-based battery analytics research prototype that estimates full-discharge capacity using the first 15 minutes of battery discharge data.

## Project Overview

This project uses battery voltage, current and temperature measurements to estimate battery capacity from early discharge signatures.

The current implementation focuses on early battery capacity estimation. Advanced battery health forecasting and second-life readiness classification are intended future extensions.

## Key Features

- Raw battery sensor CSV processing.
- Reference-discharge session identification.
- Early discharge feature extraction (900 seconds).
- Artificial Neural Network (ANN) capacity estimation.
- Linear Regression benchmark comparison.
- Model evaluation using MAE, RMSE and R².

## Model Performance

ANN — 900-second window, nested 5-fold GroupKFold evaluation:

| Metric | Result |
|---|---:|
| MAE | 0.03752 Ah |
| RMSE | 0.05302 Ah |
| R² | 0.93758 |
| Battery Macro MAE | 0.03686 Ah |

These results are from grouped cross-validation on the training battery groups, not an independent external test.

## Tech Stack

- Python 3.13
- TensorFlow / Keras
- Scikit-learn
- Pandas and NumPy
- Streamlit

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Input Data

The application accepts compatible raw battery CSV logs containing:

- time
- mode
- mission_type
- voltage_load
- current_load
- temperature_battery

## Disclaimer

This is a research prototype. Predictions are not certified battery health, safety or second-life suitability assessments.
