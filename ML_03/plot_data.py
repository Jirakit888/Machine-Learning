import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_data(train_data):

    os.makedirs("result_plot", exist_ok=True)

    # กราฟจำนวนข้อมูลแต่ละคลาส
    plt.figure(figsize=(8, 5))

    sns.countplot(
        x=train_data.iloc[:, -1].astype(int)
    )

    plt.title("ECG Heartbeat Class Distribution")
    plt.xlabel("Heartbeat Class")
    plt.ylabel("Number of Samples")

    plt.savefig("result_plot/class_distribution.png")
    plt.show()

    # กราฟสัญญาณ ECG ตัวอย่าง
    plt.figure(figsize=(10, 4))

    signal = train_data.iloc[0, :-1]

    plt.plot(signal)

    plt.title("ECG Heartbeat Signal")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")

    plt.savefig("result_plot/ecg_signal.png")
    plt.show()
