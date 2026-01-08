# ==============================
# Customer Segmentation Project
# ==============================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("customer_segmentation.csv")

print("Dataset Loaded Successfully!\n")
print(df.head())

# Select Features
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans Model
kmeans = KMeans(n_clusters=5, random_state=42)
df['Customer_Segment'] = kmeans.fit_predict(X_scaled)

# Output Results
print("\nCustomer Segments Added:\n")
print(df.head())

print("\nCustomer count in each segment:\n")
print(df['Customer_Segment'].value_counts())

# Visualization
plt.figure()
plt.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Customer_Segment']
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.show()
