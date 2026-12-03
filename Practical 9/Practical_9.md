# DL_9 – Slot Filling using Recurrent Neural Networks

## Problem Statement
Perform slot filling, a sequence-labelling task in Natural Language Understanding, by tagging each word of a flight-booking request (for example, source and destination cities) using a Bidirectional LSTM.

## Activities Performed
- Created a small labelled dataset of 20 flight-related sentences with BIO slot tags
- Tokenized and padded the sentences, and encoded the slot labels as integers
- Split the data into training and test sets
- Built a Bidirectional LSTM model for token-level classification
- Trained and evaluated the model (token accuracy and classification report)
- Plotted accuracy/loss curves and tested the model on new sentences

## Tech Stack
- Python
- TensorFlow / Keras (Embedding, Bidirectional LSTM)
- scikit-learn
- NumPy
- Matplotlib

## Workflow
1. Defined 20 sentences such as `"book a flight from mumbai to delhi"` with tags `O`, `B-fromloc.city`, `B-toloc.city`
2. Tokenized with Keras `Tokenizer` (with an `<OOV>` token) and padded sequences to the maximum length (8)
3. Built a label mapping (`PAD` = 0, `B-fromloc.city` = 1, `B-toloc.city` = 2, `O` = 3) and encoded the tags
4. Split the data 80/20 (16 training, 4 test sentences)
5. Built the model: `Embedding(64)` → `Bidirectional(LSTM(64, return_sequences=True))` → `Dense(4, Softmax)`
6. Compiled with `adam` and `sparse_categorical_crossentropy`, trained for 30 epochs (batch size 2, `validation_split=0.2`)
7. Evaluated on the test set, ignoring padding tokens, and printed a classification report
8. Wrote a `predict_slots()` function that tags the words of any new sentence

## Results

| Metric | Value |
|--------|-------|
| Test Loss | 0.1375 |
| Test Accuracy | 1.0000 |
| Token-level Accuracy | 1.0000 |

**Classification Report (test tokens):**
| Tag | Precision | Recall | F1-Score | Support |
|-----|-----------|--------|----------|---------|
| B-fromloc.city | 1.00 | 1.00 | 1.00 | 4 |
| B-toloc.city | 1.00 | 1.00 | 1.00 | 4 |
| O | 1.00 | 1.00 | 1.00 | 20 |

**Sample prediction:**
```
Sentence: book a flight from nagpur to chennai
nagpur   B-fromloc.city
chennai  B-toloc.city
(all other words: O)
```

The perfect scores come from a very small, highly repetitive dataset (only 28 test tokens), so they do not show how well the model would generalize. In the demo, `"find a flight from pune to goa"` missed the source city `pune`. A larger dataset such as ATIS would give a more reliable evaluation.

## How to Run
```bash
pip install tensorflow scikit-learn numpy matplotlib
jupyter notebook DL_9.ipynb
```

## Author
Sukhada Bhoyar - 23070521033
