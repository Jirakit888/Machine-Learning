
from load_data import load_data
from preprocess import preprocess_data
from plot_data import plot_data
from decision_tree import train_decision_tree
from fine_tune import fine_tune_model
from dt_test import test_model

def main():

    print("===== ECG HEARTBEAT CLASSIFICATION =====")

    # 1. โหลดข้อมูล
    train_data, test_data = load_data()

    # 2. เตรียมข้อมูล
    X_train, X_val, y_train, y_val, X_test, y_test = (
        preprocess_data(train_data, test_data)
    )

    # 3. แสดงกราฟข้อมูล
    plot_data(train_data)

    # 4. สร้างโมเดล Decision Tree
    model = train_decision_tree(
        X_train, y_train, X_val, y_val
    )

    # 5. ปรับแต่งโมเดล
    best_model = fine_tune_model(
        X_train, y_train
    )

    # 6. ทดสอบโมเดลที่ปรับแต่งแล้ว
    test_model(
        best_model, X_test, y_test
    )

    print("\n===== PROJECT COMPLETED =====")


if __name__ == "__main__":
    main()
