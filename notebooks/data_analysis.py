import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set paths
data_path = "../data/processed/channel_months.csv"
plots_path = "../results/plots"

os.makedirs(plots_path, exist_ok=True)

# Load dataset
df = pd.read_csv(data_path)
print("✅ Data Loaded — Shape:", df.shape)
df.head()

# Check missing values and data types
print("\n🔍 Data Info:")
print(df.info())
print("\n🧩 Missing Values:")
print(df.isnull().sum())

# Fill or handle missing values if any
df.fillna(0, inplace=True)
# Quick statistics
print("\n📊 Summary Statistics:")
print(df.describe())

# Histogram for numerical columns
df.hist(figsize=(12, 8), bins=15)
plt.suptitle("Distribution of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()
plt.savefig(os.path.join(plots_path, "numerical_distributions.png"))

# Correlation matrix
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{plots_path}/correlation_heatmap.png")
plt.show()

# Scatter plot: Subscribers vs Average Views per Video
plt.figure(figsize=(10,6))
sns.barplot(data=df, x="channel_title", y="avg_views_per_video")
plt.xticks(rotation=45, ha="right")
plt.title("Average Views per Video — Channel Comparison")
plt.tight_layout()
plt.savefig(f"{plots_path}/avg_views_per_video.png")
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=df, x="channel_title", y="subscribers_now")
plt.xticks(rotation=45, ha="right")
plt.title("Current Subscribers — Channel Comparison")
plt.tight_layout()
plt.savefig(f"{plots_path}/subscribers_now.png")
plt.show()
plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x="avg_views_per_video", y="subscribers_now", hue="channel_title", s=100)
plt.title("Views vs Subscribers")
plt.xlabel("Average Views per Video")
plt.ylabel("Current Subscribers")
plt.tight_layout()
plt.savefig(f"{plots_path}/views_vs_subscribers.png")
plt.show()

# Save cleaned data
# Save updated dataframe (with engagement rate etc.)
output_path = "../data/processed/channel_months_cleaned.csv"
df.to_csv(output_path, index=False)
print("💾 Cleaned data saved to:", output_path)
print("✅ channel_months_cleaned.csv saved! Rows:", len(df))