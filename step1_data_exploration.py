# step1_data_exploration.py
import pandas as pd

# Load dataset
data = pd.read_csv("heart_disease_dataset.csv")

# Display first few rows
print("Dataset Preview:\n", data.head())

# Check basic info
print("\nDataset Info:")
print(data.info())

# Descriptive statistics
print("\nSummary Statistics:")
print(data.describe())

# Check for missing values
print("\nMissing Values in Each Column:")
print(data.isnull().sum())
