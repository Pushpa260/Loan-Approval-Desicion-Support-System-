import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset (same folder)
data = pd.read_csv("dataset.cv")

# Encode categorical columns
le = LabelEncoder()
for col in ['Gender', 'Married', 'Education', 'Loan_Status']:
    data[col] = le.fit_transform(data[col])

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# User input
print("\n--- Loan Prediction ---")
gender = int(input("Gender (0=Female, 1=Male): "))
married = int(input("Married (0=No, 1=Yes): "))
education = int(input("Education (0=Not Graduate, 1=Graduate): "))
income = int(input("Applicant Income: "))
loan_amount = int(input("Loan Amount: "))
credit = int(input("Credit History (0=Bad, 1=Good): "))

new_data = np.array([[gender, married, education, income, loan_amount, credit]])
result = model.predict(new_data)

print("✅ Loan Approved" if result[0] == 1 else "❌ Loan Rejected")