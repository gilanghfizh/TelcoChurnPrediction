!pip install reportlab

from google.colab import files
uploaded = files.upload()

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report
import math

file_name = list(uploaded.keys())[0]
df = pd.read_csv(file_name)

print("Dataset Loaded:", file_name)

print("\n=== 5 BARIS PERTAMA DATASET ===")
display(df.head())

print("\n=== INFORMASI DATA SEBELUM PREPROCESSING ===")
print(df.info())

print("\n=== JUMLAH MISSING VALUE SETIAP KOLOM ===")
print(df.isnull().sum())


print("\n=== PREPROCESSING DIMULAI ===")

if 'customerID' in df.columns:
    df.drop(columns=['customerID'], inplace=True)

if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

print("\n=== INFORMASI DATA SETELAH PREPROCESSING ===")
print(df.info())


print("\n=== MELAKUKAN UNDERSAMPLING (MENYEIMBANGKAN DATA 50:50) ===")

df_majority = df[df.Churn == 0]  # Tidak churn (banyak)
df_minority = df[df.Churn == 1]  # Churn (sedikit)

from sklearn.utils import resample

df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),  # samakan jumlah
    random_state=42
)

df_balanced = pd.concat([df_majority_downsampled, df_minority])
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print("\n=== DISTRIBUSI KELAS SETELAH BALANCING ===")
print(df_balanced['Churn'].value_counts())


def entropy(class_series):
    counts = class_series.value_counts()
    total = len(class_series)
    ent = 0
    for c in counts:
        p = c / total
        ent -= p * math.log2(p)
    return ent

dataset_entropy = entropy(df_balanced['Churn'])
print(f"\n=== ENTROPY DATASET SETELAH BALANCING: {dataset_entropy:.4f} ===")


X = df_balanced.drop(columns=['Churn'])
y = df_balanced['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\nSplit Data Selesai!")


model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,      # BATASI KEDALAMAN POHON
    random_state=42
)

model.fit(X_train, y_train)
print("Training Selesai!")


y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\n=== HASIL AKURASI ===")
print("Accuracy:", acc)

print("\n=== CLASSIFICATION REPORT ===")
print(report)


print("\n=== RULES POHON KEPUTUSAN (C4.5) ===")
rules = export_text(model, feature_names=list(X.columns))
print(rules)


plt.figure(figsize=(26, 12))
from sklearn.tree import plot_tree
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.show()


plt.figure(figsize=(6, 6))
df_balanced['Churn'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    startangle=90,
    labels=["Tidak Churn (0)", "Churn (1)"],
    colors=["skyblue", "salmon"]
)
plt.title("Distribusi Churn Setelah Undersampling (50:50)")
plt.ylabel("")
plt.show()


numerical_cols = df_balanced.select_dtypes(include=['int64', 'float64']).columns

plt.figure(figsize=(14, 8))
df_balanced[numerical_cols].boxplot()
plt.title("Boxplot Fitur Numerik")
plt.xticks(rotation=45)
plt.show()


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Tidak Churn", "Churn"],
            yticklabels=["Tidak Churn", "Churn"])
plt.title("Confusion Matrix Model C4.5")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.show()


hasil_txt = "hasil_c45.txt"

with open(hasil_txt, "w") as f:
    f.write("=== HASIL TRAINING MODEL C4.5 ===\n\n")
    f.write(f"Akurasi: {acc}\n\n")
    f.write("=== Classification Report ===\n")
    f.write(report + "\n\n")
    f.write("=== Rules Pohon Keputusan ===\n")
    f.write(rules)

print("\nTXT berhasil dibuat:", hasil_txt)

files.download(hasil_txt)
