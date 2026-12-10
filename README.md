# Predicting Student Dropout and Academic Success (CMP6202)

This project predicts whether a university student will **drop out**, **still be enrolled** or **graduate**,
using machine learning in Python (scikit learn).

## Dataset
* Predict Students' Dropout and Academic Success, UCI Machine Learning Repository (id 697)
* Link: https://archive.ics.uci.edu/dataset/697
* DOI: 10.24432/C5MC89
* Licence: CC BY 4.0
* 4,424 rows, 36 input columns, 1 target column

## Files
| File / folder | What it is |
| --- | --- |
| `student_dropout_analysis.ipynb` | The main notebook, with all outputs |
| `student_dropout_analysis.py` | The same code as a plain Python script |
| `data/data.csv` | The raw dataset |
| `figures/` | All charts made by the notebook |
| `results/` | Tables of results (CSV) |
| `requirements.txt` | Python packages needed |

## How to run
1. Install Python 3.10 or newer.
2. Install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Open the notebook and run all cells:
   ```
   jupyter notebook student_dropout_analysis.ipynb
   ```
   Or run the script: `python student_dropout_analysis.py`

The random seed is set to 42, so you should get the same results each time.
The full run takes about 10 to 15 minutes on a normal laptop (most of the time is the hyperparameter search).

## Main results (test set, 885 students)
| Model | Macro F1 | Accuracy | ROC AUC |
| --- | --- | --- | --- |
| Baseline (always Graduate) | 0.222 | 0.499 | 0.500 |
| Logistic Regression | 0.698 | 0.732 | 0.886 |
| Random Forest | 0.713 | 0.757 | 0.887 |
| Hist Gradient Boosting | 0.684 | 0.729 | 0.880 |
