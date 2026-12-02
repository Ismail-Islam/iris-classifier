# Iris Classifier (Decision Tree)

## Overview

End-to-end ML example from the AI Fundamentals course → builds a decision-tree classifier on the classic Iris dataset using scikit-learn.

The model looks at four measurements of an iris flower (sepal length, sepal width, petal length, petal width) and predicts which of three species it is: *setosa*, *versicolor* or *virginica*.

## Quick start

```bash
git clone https://github.com/Ismail-Islam/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate   # Windows PowerShell: venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
```

Options:

```bash
python src/train.py --test-size 0.2 --random-state 42
```

The script prints the accuracy and a per-species report, and saves:

- `outputs/confusion_matrix.png`: where the model was right and wrong
- `outputs/model.joblib`: the trained model

To open the walk-through notebook:

```bash
jupyter notebook notebooks/iris_model.ipynb
```

## Results

| Measure | Result |
|---|---|
| Test accuracy (20% split, `random_state=42`) | 100% (30/30 flowers) |
| 5-fold cross-validation accuracy | about 95% (folds 90%–100%) |
| Most important features | petal length and petal width |

The single test split scores 100%, but cross-validation is the fairer estimate: about 95% on unseen flowers. Setosa is always classified correctly. The occasional mistakes are between versicolor and virginica, whose measurements overlap.

## Project structure

```
iris-classifier/
├── data/                 # empty – Iris is loaded from scikit-learn
├── notebooks/
│   └── iris_model.ipynb  # walk-through notebook
├── src/
│   └── train.py          # reproducible CLI script
├── tests/
│   └── test_train.py     # basic pytest
├── outputs/
│   ├── confusion_matrix.png
│   └── model.joblib
├── .gitattributes
├── .gitignore
├── license.txt
├── readme.md
└── requirements.txt
```

## Tests

```bash
pytest
```

Checks that the model's test accuracy is at least 0.9 and that the confusion-matrix figure is saved.

## License

MIT. See [license.txt](license.txt).
