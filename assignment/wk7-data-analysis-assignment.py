import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
# Load the Iris dataset
try:
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame
    df['species'] = df['target'].map(dict(enumerate(iris_data.target_names)))
    print("Dataset loaded successfully.\n")
except Exception as e:
    print(f"Error loading dataset: {e}")
    df = None

# Display the first few rows
print("First few rows of the dataset:")
print(df.head())

# Explore the structure
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Clean the dataset (drop rows with missing values)
df_cleaned = df.dropna()

# Task 2: Basic Data Analysis

# Basic statistics
print("\nBasic Statistics:")
print(df_cleaned.describe())

# Group by species and compute mean
print("\nMean of numerical columns grouped by species:")
print(df_cleaned.groupby('species').mean(numeric_only=True))

# Task 3: Data Visualization
# Set seaborn style
sns.set(style="whitegrid")

# Line Chart: sepal length over index (using index as time)
plt.figure(figsize=(10, 5))
plt.plot(df_cleaned.index, df_cleaned['sepal length (cm)'], label='Sepal Length')
plt.title("Line Chart of Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar Chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df_cleaned, ci=None)
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram: Distribution of Sepal Length
plt.figure(figsize=(8, 5))
sns.histplot(df_cleaned['sepal length (cm)'], bins=20, kde=True)
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df_cleaned)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()
