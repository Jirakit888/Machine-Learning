from sklearn.model_selection import train_test_split

def preprocess_data(train_data, test_data):

    # แยก Features และ Label
    X = train_data.iloc[:, :-1]
    y = train_data.iloc[:, -1].astype(int)

    # แยกข้อมูล Train และ Validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # แยกข้อมูล Test
    X_test = test_data.iloc[:, :-1]
    y_test = test_data.iloc[:, -1].astype(int)

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return X_train, X_val, y_train, y_val, X_test, y_test
