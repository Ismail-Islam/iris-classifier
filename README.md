# iris_classifier

My first AI model, built for the IT Career Switch **Step 1: AI Foundation Course**, Section 5: *"Validate your GitHub project - Building your first AI Model"*.

It trains a **Random Forest** classifier (scikit-learn) on the classic Iris dataset to tell three species of iris flower apart (setosa, versicolor, virginica) from four measurements: sepal length, sepal width, petal length and petal width.

## Project structure

```
iris-classifier
|
|--- notebooks
|     |--- iris_model.ipynb     # the train.py code run cell by cell
|
|--- src
|     |--- train.py             # trains the model and saves the outputs
|
|--- outputs
|     |--- confusion_matrix.png
|     |--- model.joblib
|
|--- .gitignore
|--- README.md
|--- requirements.txt
```

## How to run it

Windows (Command Prompt):

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
```

macOS or Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

Output:

```
Model Accuracy: 1.00
Model and confusion matrix saved in outputs/
```

The script creates `outputs/confusion_matrix.png` (where the model was right and wrong) and `outputs/model.joblib` (the trained model).
