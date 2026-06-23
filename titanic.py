import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("train.csv")

print(df.head())

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin
df.drop("Cabin", axis=1, inplace=True)

# Convert categorical columns
df["Sex"] = df["Sex"].map({"male":0, "female":1})

df["Embarked"] = df["Embarked"].map({
    "S":0,
    "C":1,
    "Q":2
})

# Basic plots
sns.countplot(x="Survived", data=df)
plt.savefig("survival_count.png")
plt.close()

sns.countplot(x="Sex", hue="Survived", data=df)
plt.savefig("gender_survival.png")
plt.close()

# Remove unnecessary columns
df.drop(
    ["PassengerId", "Name", "Ticket"],
    axis=1,
    inplace=True
)

# Features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print(
    "Logistic Regression Accuracy:",
    accuracy_score(y_test, lr_pred)
)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print(
    "Random Forest Accuracy:",
    accuracy_score(y_test, rf_pred)
)

# Save model
joblib.dump(rf, "titanic_model.pkl")

print("Model saved successfully!")