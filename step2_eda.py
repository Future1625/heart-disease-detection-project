# step2_eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("heart_disease_dataset.csv")

# Distribution of Heart Disease (Target variable)
plt.figure(figsize=(5,4))
sns.countplot(x='heart_disease', data=data)
plt.title("Distribution of Heart Disease Cases")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# Age distribution by heart disease
plt.figure(figsize=(8,5))
sns.histplot(data=data, x='age', hue='heart_disease', kde=True, bins=30)
plt.title("Age Distribution by Heart Disease")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,10))
corr = data.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# Boxplot: Cholesterol vs Heart Disease
plt.figure(figsize=(7,5))
sns.boxplot(x='heart_disease', y='cholesterol', data=data)
plt.title("Cholesterol Levels by Heart Disease Status")
plt.show()
