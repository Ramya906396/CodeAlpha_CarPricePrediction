# ==========================================
# CodeAlpha Task 3
# Car Price Prediction with Machine Learning
# ==========================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Set Plot Style
sns.set(style="whitegrid")

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("car data.csv")

# ==========================================
# Explore Dataset
# ==========================================

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

# ==========================================
# Data Cleaning
# ==========================================

print("\nMissing Values")
print(df.isnull().sum())

# Remove Missing Values
df.dropna(inplace=True)

print("\nDuplicate Rows")
print(df.duplicated().sum())

# Remove Duplicates
df.drop_duplicates(inplace=True)

# ==========================================
# Feature Engineering
# ==========================================

# Create Car Age Feature
df["Car_Age"] = 2025 - df["Year"]

# ==========================================
# Exploratory Data Analysis (EDA)
# ==========================================

# Selling Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], bins=20, kde=True)
plt.title("Distribution of Selling Price")
plt.xlabel("Selling Price")
plt.show()

# Fuel Type vs Selling Price
plt.figure(figsize=(7,5))
sns.boxplot(x="Fuel_Type",
            y="Selling_Price",
            data=df)
plt.title("Fuel Type vs Selling Price")
plt.show()

# Transmission vs Selling Price
plt.figure(figsize=(7,5))
sns.boxplot(x="Transmission",
            y="Selling_Price",
            data=df)
plt.title("Transmission vs Selling Price")
plt.show()

# Selling Type vs Selling Price
plt.figure(figsize=(7,5))
sns.boxplot(x="Selling_type",
            y="Selling_Price",
            data=df)
plt.title("Selling Type vs Selling Price")
plt.show()

# Correlation Heatmap
df_encoded = pd.get_dummies(df, drop_first=True)

plt.figure(figsize=(12,8))
sns.heatmap(df_encoded.corr(),
            cmap="coolwarm",
            annot=False)

plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# Prepare Data for Machine Learning
# ==========================================

X = df.drop(["Selling_Price", "Car_Name"], axis=1)

y = df["Selling_Price"]

# Convert Categorical Data
X = pd.get_dummies(X, drop_first=True)

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Build Linear Regression Model
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# Model Evaluation
# ==========================================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n==============================")
print("Model Evaluation")
print("==============================")

print("Mean Absolute Error :", mae)
print("Mean Squared Error :", mse)
print("Root Mean Squared Error :", rmse)
print("R2 Score :", r2)

# ==========================================
# Actual vs Predicted
# ==========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test,
            predictions,
            color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Selling Price")

plt.show()

# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

importance = importance.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nTop Features Affecting Selling Price")
print(importance.head(10))

# ==========================================
# Save Cleaned Dataset
# ==========================================

df.to_csv("Cleaned_Car_Data.csv", index=False)

print("\nCleaned dataset saved successfully!")

# ==========================================
# Final Summary
# ==========================================

print("\n==============================")
print("Project Summary")
print("==============================")

print("Original Dataset Shape :", (301, 9))
print("Cleaned Dataset Shape :", df.shape)

print("\nMachine Learning Algorithm Used : Linear Regression")

print("\nEvaluation Metrics")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)
print("R2 Score :", r2)

print("\nCar Price Prediction Completed Successfully!")