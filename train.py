# train.py
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.3, random_state=42)

# Model 1: Logistic Regression
model1 = LogisticRegression(max_iter=2000)
model1.fit(X_train, y_train)
acc1 = model1.score(X_test, y_test)
print(f"Logistic Regression Accuracy: {acc1:.4f}")
joblib.dump(model1, "model1.pkl")

# Model 2: Decision Tree
model2 = DecisionTreeClassifier()
model2.fit(X_train, y_train)
acc2 = model2.score(X_test, y_test)
print(f"Decision Tree Accuracy: {acc2:.4f}")
joblib.dump(model2, "model2.pkl")
