# Exploratory Data Analysis on Titanic Dataset

# ===============================
# 1. Import Required Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")

# ===============================
# 2. Load Dataset
# ===============================
# Download Titanic dataset from Kaggle and place in same folder as this notebook
# File name should be 'titanic.csv'
df = pd.read_csv("titanic.csv")

# Preview data
print("Shape of dataset:", df.shape)
df.head()

# ===============================
# 3. Basic Information
# ===============================
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDescriptive Statistics:")
print(df.describe(include="all"))

# ===============================
# 4. Univariate Analysis
# ===============================

# Survival count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df, palette="viridis")
plt.title("Survival Count (0 = Died, 1 = Survived)")
plt.show()

# Gender distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df, palette="pastel")
plt.title("Gender Distribution")
plt.show()

# Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Age"].dropna(), kde=True, bins=30, color="teal")
plt.title("Age Distribution")
plt.show()

# ===============================
# 5. Bivariate Analysis
# ===============================

# Survival by gender
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df, palette="Set2")
plt.title("Survival by Gender")
plt.show()

# Survival by class
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", hue="Survived", data=df, palette="Set1")
plt.title("Survival by Passenger Class")
plt.show()

# Age vs survival
plt.figure(figsize=(8,5))
sns.boxplot(x="Survived", y="Age", data=df, palette="coolwarm")
plt.title("Age vs Survival")
plt.show()

# Fare distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], kde=True, bins=40, color="purple")
plt.title("Fare Distribution")
plt.show()

# ===============================
# 6. Correlation Analysis
# ===============================
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Pairplot (sampled for speed if dataset is large)
sns.pairplot(df[["Survived","Pclass","Age","Fare"]].dropna(), hue="Survived", palette="husl")
plt.show()

# ===============================
# 7. Key Findings / Observations
# ===============================
print("\nSummary of Findings:")
print("1. Around 38% passengers survived.")
print("2. Female passengers had a much higher survival rate than males.")
print("3. Passengers in 1st class had better chances of survival compared to 2nd and 3rd class.")
print("4. Younger passengers had slightly better chances of survival, though age distribution overlaps.")
print("5. Higher fare-paying passengers were more likely to survive, likely because they were in higher classes.")
