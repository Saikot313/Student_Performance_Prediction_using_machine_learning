import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = {
    "study_hours": [1, 2, 3, 4, 5, 6],
    "attendance": [60, 65, 70, 80, 85, 90],
    "result": [0, 0, 0, 1, 1, 1]  # 1 = Pass, 0 = Fail
}

df = pd.DataFrame(data)

X = df[["study_hours", "attendance"]]
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Predict student
student = [[5, 85]]
print("Pass" if model.predict(student)[0] == 1 else "Fail")
