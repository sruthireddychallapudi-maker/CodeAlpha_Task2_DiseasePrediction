import pandas as pd
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    'Age': [25, 45, 35, 50, 28],
    'BloodPressure': [120, 140, 130, 150, 110],
    'SugarLevel': [80, 160, 90, 180, 70],
    'Disease': [0, 1, 0, 1, 0]
}

# Create dataframe
df = pd.DataFrame(data)

# Input features
X = df[['Age', 'BloodPressure', 'SugarLevel']]

# Output
y = df['Disease']

# Create ML model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict new patient data
prediction = model.predict([[40, 145, 170]])

if prediction[0] == 1:
    print("Patient may have Disease")
else:
    print("Patient is Healthy")