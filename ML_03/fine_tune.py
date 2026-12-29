
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
import joblib
import os

def fine_tune_model(X_train, y_train):

    # กำหนดค่าที่ต้องการทดลอง
    params = {
        "criterion": ["gini", "entropy"],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 10]
    }

    model = DecisionTreeClassifier(
        random_state=42
    )

    # ค้นหาค่าที่ดีที่สุด
    grid_search = GridSearchCV(
        model,
        params,
        cv=3,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Score:")
    print(grid_search.best_score_)

    # บันทึกโมเดลที่ดีที่สุด
    os.makedirs("model", exist_ok=True)

    joblib.dump(
        grid_search.best_estimator_,
        "model/best_decision_tree.pkl"
    )

    return grid_search.best_estimator_
