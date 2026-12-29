
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def test_model(model, X_test, y_test):

    # ทำนายข้อมูล
    y_pred = model.predict(X_test)

    # คำนวณผลการทดสอบ
    accuracy = accuracy_score(y_test, y_pred)

    print("\n===== TEST RESULTS =====")
    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    # สร้างโฟลเดอร์เก็บผลลัพธ์
    os.makedirs("result_csv", exist_ok=True)
    os.makedirs("result_plot", exist_ok=True)

    # บันทึกผลการทำนาย
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    results.to_csv(
        "result_csv/prediction_results.csv",
        index=False
    )

    # สร้าง Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Decision Tree Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(
        "result_plot/confusion_matrix.png"
    )

    plt.show()
