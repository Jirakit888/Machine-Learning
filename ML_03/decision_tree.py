from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train_decision_tree(X_train, y_train, X_val, y_val):

    # สร้างโมเดล Decision Tree
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=10,
        random_state=42
    )

    # ฝึกโมเดล
    model.fit(X_train, y_train)

    # ทำนายข้อมูล Validation
    y_pred = model.predict(X_val)

    # คำนวณ Accuracy
    accuracy = accuracy_score(y_val, y_pred)

    print("\nDecision Tree Model")
    print("Accuracy:", accuracy)

    # บันทึกโมเดล
    os.makedirs("model", exist_ok=True)

    joblib.dump(
        model,
        "model/decision_tree.pkl"
    )

    return model
