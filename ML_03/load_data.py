import pandas as pd

def load_data():
    train_data = pd.read_csv(
        "mitbih_train.csv",
        header=None
    )

    test_data = pd.read_csv(
        "mitbih_test.csv",
        header=None
    )

    print("Train Data:", train_data.shape)
    print("Test Data:", test_data.shape)

    return train_data, test_data


if __name__ == "__main__":
    train, test = load_data()

    print("\nตัวอย่างข้อมูล Train")
    print(train.head())
