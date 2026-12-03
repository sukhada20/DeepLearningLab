# DL_10 – Credit Card Fraud Detection using Deep Learning

## Problem Statement
Build a deep neural network that detects fraudulent credit card transactions from a highly imbalanced dataset, and evaluate it with precision, recall and F1-score rather than accuracy alone.

## Activities Performed
- Loaded the credit card transactions dataset (`creditcard.csv`) and inspected its shape, columns and missing values
- Analysed and plotted the class distribution (normal vs fraud)
- Standardized the `Time` and `Amount` features
- Created a stratified 80/20 train-test split
- Computed class weights to handle the class imbalance
- Built, trained and evaluated a deep neural network with dropout and early stopping
- Analysed the confusion matrix and training curves

## Tech Stack
- Python
- TensorFlow / Keras
- scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn
- Google Colab

## Workflow
1. Uploaded and loaded `creditcard.csv` (1,000 rows × 13 columns: `Time`, `V1`–`V10`, `Amount`, `Class`)
2. Checked for missing values (none) and the class balance
3. Scaled `Time` and `Amount` with `StandardScaler`
4. Split into 800 training and 200 test samples using `stratify=y`
5. Computed balanced class weights to penalise missed fraud cases more heavily
6. Built the model: `Dense(64)` → `Dropout(0.3)` → `Dense(32)` → `Dropout(0.3)` → `Dense(16)` → `Dropout(0.2)` → `Dense(1, Sigmoid)`
7. Compiled with `adam`, `binary_crossentropy` and accuracy / precision / recall metrics
8. Trained for up to 30 epochs (batch size 256, `validation_split=0.2`) with `EarlyStopping` (patience 5)
9. Evaluated on the test set and plotted the confusion matrix and training curves

## Results

**Dataset:**
| Class | Count | Share |
|-------|-------|-------|
| Normal (0) | 970 | 97% |
| Fraud (1) | 30 | 3% |

**Class weights:** Normal = 0.5155, Fraud = 16.6667

**Model:** 3,457 trainable parameters

**Test Metrics:**
| Metric | Value |
|--------|-------|
| Accuracy  | 0.9650 |
| Precision | 0.4615 |
| Recall    | 1.0000 |
| F1-Score  | 0.6316 |

**Confusion Matrix:**
| | Predicted Normal | Predicted Fraud |
|---|---|---|
| **Actual Normal** | 187 | 7 |
| **Actual Fraud** | 0 | 6 |

The model caught all 6 fraudulent transactions in the test set (recall = 1.0) at the cost of 7 false alarms, which is a reasonable trade-off in fraud detection where a missed fraud is costlier than a false alert. With only 6 fraud cases in the test split, these numbers are indicative rather than conclusive.

## How to Run
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
jupyter notebook DL_10.ipynb
```
> The notebook uses `google.colab.files.upload()` to load `creditcard.csv`. Outside Colab, replace it with `pd.read_csv("creditcard.csv")`.

## Author
Sukhada Bhoyar - 23070521033
