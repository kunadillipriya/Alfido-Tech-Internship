
# Titanic Survival Prediction Project

## Files Included
- Advanced_Titanic_Survival_Project.ipynb
- best_titanic_model.pkl
- titanic.csv

## Goal
Predict Titanic passenger survival using machine learning.

## Features Used
- Passenger title extraction
- Family size
- Cabin presence
- Missing value handling
- Encoding & scaling

## Best Model
Logistic Regression

## Accuracy
1.0

## Run Predictions

```python
import pickle
import pandas as pd

with open("best_titanic_model.pkl", "rb") as f:
    model = pickle.load(f)

sample_data = pd.read_csv("sample.csv")

predictions = model.predict(sample_data)

print(predictions)
```
