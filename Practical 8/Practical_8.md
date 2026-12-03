# DL_8 – Stock Market Prediction using Recurrent Neural Networks

## Problem Statement
Predict the closing price of the NASDAQ index from historical data using a Recurrent Neural Network (stacked LSTM) and evaluate the forecast with standard error metrics.

## Activities Performed
- Downloaded the NASDAQ dataset from Kaggle using `kagglehub`
- Sorted the data by date and selected the `Close` price as the target series
- Scaled the data with `MinMaxScaler` and split it 80% train / 20% test
- Converted the series into 60-day sliding-window sequences
- Built and trained a two-layer LSTM model
- Converted predictions back to real prices and computed MAE and RMSE
- Plotted actual vs predicted prices

## Tech Stack
- Python
- TensorFlow / Keras (LSTM)
- scikit-learn
- Pandas / NumPy
- Matplotlib
- kagglehub

## Workflow
1. Loaded `nasdq.csv` (daily data from 2010 with Open, High, Low, Close, Volume and macro features) and sorted by `Date`
2. Selected the `Close` column and scaled it to [0, 1] with `MinMaxScaler`
3. Split into training (first 80%) and test (last 20%) data
4. Created sequences with a window of 60 previous days to predict the next day
5. Reshaped inputs to `(samples, 60, 1)`
6. Built the model: `LSTM(50, return_sequences=True)` → `LSTM(50)` → `Dense(1)`
7. Compiled with `adam` and `mean_squared_error`, trained for 10 epochs with batch size 32
8. Predicted on the test set, inverse-transformed the values and computed error metrics

## Results

**Training:** loss dropped from 0.0076 (epoch 1) to about 0.00012 (epoch 10) on scaled data.

**Error Metrics (on actual price scale):**
| Metric | Value |
|--------|-------|
| MAE    | 1.4384 |
| RMSE   | 1.8595 |

The predicted curve closely follows the actual NASDAQ closing prices on the test period.

## How to Run
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib kagglehub
jupyter notebook DL_8.ipynb
```

## Author
Sukhada Bhoyar - 23070521033
