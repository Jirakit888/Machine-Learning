# ML-03 Classification: ECG Heartbeat

This project uses Machine Learning with a Decision Tree Classifier to classify Electrocardiogram (ECG) heartbeat signals into five different heartbeat classes. The project includes data loading, preprocessing, data visualization, model training, hyperparameter tuning, and model testing. The results are saved as CSV files and displayed using graphs.

## Dataset and Experiment Setup

| Setting | Value |
|---|---|
| Dataset | [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Source | MIT-BIH Arrhythmia Database |
| Raw data | ECG heartbeat signals stored in CSV format |
| Features | 187 ECG signal values per sample |
| Class label | 5 classes (0, 1, 2, 3, 4) |
| Training data | mitbih_train.csv |
| Testing data | mitbih_test.csv |
| Preprocessing | Separate features and target labels |
| Train / Validation | 80 / 20 split from training data |
| Algorithm | DecisionTreeClassifier |
| Models | Baseline Decision Tree and Tuned Decision Tree |
| Tuning | GridSearchCV for hyperparameter optimization |
| Metrics | Accuracy, Precision, Recall, F1-score, Confusion Matrix |

### Heartbeat Classes

| Class | Description |
|---|---|
| 0 | Normal Beat (N) |
| 1 | Supraventricular Ectopic Beat (S) |
| 2 | Ventricular Ectopic Beat (V) |
| 3 | Fusion Beat (F) |
| 4 | Unknown Beat (Q) |

## Project Structure

```text
ML_03/
│
├── model/
│   ├── decision_tree.pkl
│   └── best_decision_tree.pkl
│
├── result_csv/
│   └── prediction_results.csv
│
├── result_plot/
│   ├── class_distribution.png
│   ├── ecg_signal.png
│   └── confusion_matrix.png
│
├── mitbih_train.csv
├── mitbih_test.csv
│
├── load_data.py       # Step 1: Load ECG dataset
├── preprocess.py      # Step 2: Preprocess data
├── plot_data.py       # Step 3: Visualize ECG data
├── decision_tree.py   # Step 4: Train baseline model
├── fine_tune.py       # Step 5: Hyperparameter tuning
├── dt_test.py         # Step 6: Test and evaluate models
├── run_proj.py        # Run the entire project
│
├── requirements.txt
└── README.md
```

Each Python file is responsible for a specific step of the machine learning workflow. The main program runs all steps in sequence.

## Classification Performance

The Decision Tree model was evaluated using the test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 95.81% |
| Precision (Macro) | 81.58% |
| Recall (Macro) | 81.86% |
| F1-score (Macro) | 81.68% |

### Confusion Matrix

The confusion matrix shows the comparison between actual heartbeat classes and predicted classes.

![Decision Tree Confusion Matrix](result_plot/confusion_matrix.png)

The model performs well on Normal (Class 0) and Unknown (Class 4) heartbeat signals. Some classification errors occur between different heartbeat classes, especially in the minority classes.

## Data Visualization

The project generates three main visualizations.

### 1. ECG Heartbeat Class Distribution

Shows the number of samples in each heartbeat class.

![ECG Heartbeat Class Distribution](result_plot/class_distribution.png)

### 2. ECG Heartbeat Signal

Displays an example of an ECG waveform.

![ECG Heartbeat Signal](result_plot/ecg_signal.png)

### 3. Decision Tree Confusion Matrix

Shows the classification performance of the model by comparing actual and predicted classes.

![Decision Tree Confusion Matrix](result_plot/confusion_matrix.png)

## Fine-Tuning Decision Tree Parameters

GridSearchCV is used to find suitable hyperparameters for the Decision Tree model.

| Parameter | Values tested |
|---|---|
| criterion | gini, entropy |
| max_depth | 10, 20, None |
| min_samples_split | 2, 10 |
| Cross-validation | 3-fold |

The tuning process searches for suitable model parameters using F1-score (Macro) as the evaluation metric.

## Tech Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Installation on Windows

Run the following commands from the project folder.

### 1. Set Up

Check Python version:

```powershell
python --version
```

Create a virtual environment:

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\activate
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

### 2. Install Libraries

```powershell
pip install -r requirements.txt
```

### 3. Dataset

Download the dataset from Kaggle:

[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)

Place the two CSV files in the project root directory:

```text
mitbih_train.csv
mitbih_test.csv
```

### 4. Run the Project

Run the complete project:

```powershell
python run_proj.py
```

Or run individual steps:

```powershell
python load_data.py
python run_proj.py
```

## Summary

This project demonstrates the use of a Decision Tree Classifier for ECG heartbeat classification. The model achieved approximately 95.81% accuracy on the test dataset.

The results show that Decision Tree can classify ECG heartbeat signals effectively. However, the dataset has an imbalanced class distribution, which can affect the model's performance on minority classes.

Hyperparameter tuning and further model optimization may help improve classification performance, especially for less frequent heartbeat classes.

## References

[1] Shayan Fazeli, ECG Heartbeat Categorization Dataset, Kaggle.

https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] MIT-BIH Arrhythmia Database, PhysioNet.

https://physionet.org/content/mitdb/1.0.0/

[3] Scikit-learn Documentation, Decision Trees.

https://scikit-learn.org/stable/modules/tree.html