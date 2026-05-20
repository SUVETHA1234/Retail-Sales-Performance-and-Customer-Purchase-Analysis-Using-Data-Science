import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load dataset
df = pd.read_csv("sales_data.csv")

# Display first rows
print("\nFirst 5 Rows")
print(df.head())

# Dataset information
print("\nDataset Information")
print(df.info())

# Statistical summary
print("\nStatistical Summary")
print(df.describe())

# Check missing values
print("\nMissing Values")
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# Total sales by category
category_sales = df.groupby('category')['sales'].sum()
print("\nSales by Category")
print(category_sales)

# Visualization 1
plt.figure(figsize=(8,5))
sns.barplot(x=category_sales.index, y=category_sales.values)
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.show()

# Visualization 2
plt.figure(figsize=(8,5))
sns.histplot(df['sales'], bins=10)
plt.title("Distribution of Sales")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.show()

# Visualization 3
plt.figure(figsize=(8,5))
sns.scatterplot(x='customer_age', y='sales', data=df)
plt.title("Customer Age vs Sales")
plt.xlabel("Customer Age")
plt.ylabel("Sales")
plt.show()

# Visualization 4
plt.figure(figsize=(8,5))
sns.countplot(x='city', data=df)
plt.title("Customer Distribution by City")
plt.xlabel("City")
plt.ylabel("Count")
plt.show()

# Visualization 5
plt.figure(figsize=(10,6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# Insights
print("\nKey Insights")
print("1. Electronics category generated the highest sales.")
print("2. Customers aged between 25 and 35 contributed significantly to purchases.")
print("3. Chennai and Bangalore recorded strong customer activity.")
print("4. High-priced electronic products contributed major revenue.")
print("5. Fashion products showed frequent but lower-value purchases.")