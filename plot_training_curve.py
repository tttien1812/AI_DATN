import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "reports/training_history_v7_no_crema_delta.csv"

df = pd.read_csv(CSV_PATH)

# Accuracy curve
plt.figure(figsize=(8, 5))
plt.plot(df["accuracy"], label="Train Accuracy")
plt.plot(df["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/training_accuracy_curve_v7.png", dpi=200)
plt.close()

# Loss curve
plt.figure(figsize=(8, 5))
plt.plot(df["loss"], label="Train Loss")
plt.plot(df["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/training_loss_curve_v7.png", dpi=200)
plt.close()

print("Saved:")
print("reports/training_accuracy_curve_v7.png")
print("reports/training_loss_curve_v7.png")