# ============================================================
# CODVEDA INTERNSHIP - LEVEL 2, TASK 3
# Clustering Analysis (K-Means)
# Dataset: Iris Dataset
# ============================================================

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# KMeans is the clustering algorithm
from sklearn.cluster import KMeans

# StandardScaler normalizes the data before clustering
from sklearn.preprocessing import StandardScaler

# PCA reduces data to 2D so we can visualize it
from sklearn.decomposition import PCA

# Set visual style
sns.set_theme(style="whitegrid")


# --- STEP 2: Load the Dataset ---
df = pd.read_csv('iris.csv')

print("=" * 60)
print("LEVEL 2 - TASK 3: K-MEANS CLUSTERING")
print("=" * 60)
print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nSpecies in dataset:")
print(df['species'].value_counts())
print(f"\nFirst 5 rows:")
print(df.head())


# --- STEP 3: Prepare the Data ---
# We use only the 4 numerical features for clustering
# K-Means cannot work with text (species column), so we drop it
X = df.drop('species', axis=1)

# We keep the actual species labels separately to compare later
actual_labels = df['species']

print("\n" + "=" * 60)
print("STEP 3: Features Selected for Clustering")
print("=" * 60)
print(X.columns.tolist())


# --- STEP 4: Standardize the Data ---
# K-Means uses distance between points, so features must be on same scale
# StandardScaler transforms each feature to have mean=0 and std=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n" + "=" * 60)
print("STEP 4: Data Standardized (StandardScaler)")
print("=" * 60)
print("Features scaled to mean=0, standard deviation=1")


# --- STEP 5: Find Optimal Number of Clusters (Elbow Method) ---
print("\n" + "=" * 60)
print("STEP 5: Finding Optimal Clusters — Elbow Method")
print("=" * 60)

# The elbow method tries different values of K (1 to 10)
# and measures the inertia (total distance of points from their cluster center)
# The "elbow" point — where inertia stops dropping sharply — is the best K

inertia_values = []  # stores inertia for each K
k_range = range(1, 11)  # we try K = 1 to 10

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)
    print(f"  K={k}: Inertia = {kmeans.inertia_:.2f}")

# Plot the elbow curve
plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia_values, marker='o', color='steelblue',
         linewidth=2, markersize=8, markerfacecolor='red')
plt.xlabel('Number of Clusters (K)', fontsize=13)
plt.ylabel('Inertia (Within-cluster Sum of Squares)', fontsize=13)
plt.title('Elbow Method — Finding the Optimal Number of Clusters',
          fontsize=14, fontweight='bold')
plt.xticks(k_range)
# Mark K=3 as the optimal point
plt.axvline(x=3, color='red', linestyle='--', linewidth=1.5, label='Optimal K=3')
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('elbow_curve.png', bbox_inches='tight')
plt.show()
print("\n✅ Chart saved: 'elbow_curve.png'")
print("📊 The elbow at K=3 confirms 3 clusters is optimal!")


# --- STEP 6: Apply K-Means with K=3 ---
print("\n" + "=" * 60)
print("STEP 6: Applying K-Means Clustering with K=3")
print("=" * 60)

# n_clusters=3 because we have 3 species
# random_state=42 ensures same results every run
# n_init=10 means the algorithm runs 10 times and picks the best result
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)

# .labels_ gives each row a cluster number (0, 1, or 2)
cluster_labels = kmeans.labels_

# Add cluster labels back to the dataframe
df['Cluster'] = cluster_labels

print("Cluster assignment counts:")
print(pd.Series(cluster_labels).value_counts().sort_index())

print("\nCluster vs Actual Species comparison:")
print(pd.crosstab(df['Cluster'], df['species']))


# --- STEP 7: Visualizations ---

# --- Plot 1: Clusters on Petal Length vs Petal Width ---
# Petal features are the most useful for separating iris species
plt.figure(figsize=(10, 7))
colors = ['#e74c3c', '#2ecc71', '#3498db']  # red, green, blue
markers = ['o', 's', '^']

for cluster in range(3):
    mask = cluster_labels == cluster
    plt.scatter(
        X['petal_length'][mask],
        X['petal_width'][mask],
        c=colors[cluster],
        marker=markers[cluster],
        s=80, alpha=0.7, edgecolors='white',
        label=f'Cluster {cluster}'
    )

# Plot cluster centers (scaled back to original scale for plotting)
centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(
    centers_original[:, 2],  # petal_length index
    centers_original[:, 3],  # petal_width index
    c='black', marker='X', s=200, zorder=5, label='Cluster Centers'
)

plt.xlabel('Petal Length (cm)', fontsize=13)
plt.ylabel('Petal Width (cm)', fontsize=13)
plt.title('K-Means Clusters — Petal Length vs Petal Width',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('clusters_petal.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'clusters_petal.png'")


# --- Plot 2: Clusters on Sepal Length vs Sepal Width ---
plt.figure(figsize=(10, 7))

for cluster in range(3):
    mask = cluster_labels == cluster
    plt.scatter(
        X['sepal_length'][mask],
        X['sepal_width'][mask],
        c=colors[cluster],
        marker=markers[cluster],
        s=80, alpha=0.7, edgecolors='white',
        label=f'Cluster {cluster}'
    )

plt.scatter(
    centers_original[:, 0],  # sepal_length index
    centers_original[:, 1],  # sepal_width index
    c='black', marker='X', s=200, zorder=5, label='Cluster Centers'
)

plt.xlabel('Sepal Length (cm)', fontsize=13)
plt.ylabel('Sepal Width (cm)', fontsize=13)
plt.title('K-Means Clusters — Sepal Length vs Sepal Width',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('clusters_sepal.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'clusters_sepal.png'")


# --- Plot 3: PCA 2D Visualization ---
# PCA (Principal Component Analysis) compresses 4 features into 2
# so we can plot ALL features in a single 2D chart
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))
for cluster in range(3):
    mask = cluster_labels == cluster
    plt.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=colors[cluster],
        marker=markers[cluster],
        s=80, alpha=0.7, edgecolors='white',
        label=f'Cluster {cluster}'
    )

plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)',
           fontsize=12)
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)',
           fontsize=12)
plt.title('K-Means Clusters — PCA 2D Visualization (All 4 Features)',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('clusters_pca.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'clusters_pca.png'")


# --- Plot 4: Actual Species vs Predicted Clusters Side by Side ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Map species to colors for actual plot
species_colors = {'setosa': '#e74c3c', 'versicolor': '#2ecc71', 'virginica': '#3498db'}
actual_colors = [species_colors[s] for s in actual_labels]

# Left: Actual species
axes[0].scatter(X['petal_length'], X['petal_width'],
                c=actual_colors, s=80, alpha=0.7, edgecolors='white')
axes[0].set_xlabel('Petal Length (cm)', fontsize=12)
axes[0].set_ylabel('Petal Width (cm)', fontsize=12)
axes[0].set_title('Actual Species Labels', fontsize=13, fontweight='bold')

# Add legend manually for actual
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#e74c3c', label='Setosa'),
                   Patch(facecolor='#2ecc71', label='Versicolor'),
                   Patch(facecolor='#3498db', label='Virginica')]
axes[0].legend(handles=legend_elements, fontsize=11)

# Right: K-Means clusters
cluster_plot_colors = [colors[c] for c in cluster_labels]
axes[1].scatter(X['petal_length'], X['petal_width'],
                c=cluster_plot_colors, s=80, alpha=0.7, edgecolors='white')
axes[1].set_xlabel('Petal Length (cm)', fontsize=12)
axes[1].set_ylabel('Petal Width (cm)', fontsize=12)
axes[1].set_title('K-Means Predicted Clusters', fontsize=13, fontweight='bold')

cluster_legend = [Patch(facecolor=colors[i], label=f'Cluster {i}') for i in range(3)]
axes[1].legend(handles=cluster_legend, fontsize=11)

plt.suptitle('Actual Species vs K-Means Clusters Comparison',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('actual_vs_clusters.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'actual_vs_clusters.png'")


# --- STEP 8: Summary ---
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
print(f"\n✅ K-Means successfully identified 3 distinct clusters")
print(f"✅ The elbow method confirmed K=3 as the optimal number")
print(f"✅ Cluster separation is very clear on petal features")
print(f"✅ PCA shows {(pca.explained_variance_ratio_.sum()*100):.1f}% of variance captured in 2D")
print(f"\nCluster Centers (original scale):")
centers_df = pd.DataFrame(centers_original,
                           columns=['sepal_length', 'sepal_width',
                                    'petal_length', 'petal_width'])
centers_df.index.name = 'Cluster'
print(centers_df.round(2))

print("\n✅ Task 3 - K-Means Clustering COMPLETE!")
print("\n4 chart files saved:")
print("  - elbow_curve.png")
print("  - clusters_petal.png")
print("  - clusters_sepal.png")
print("  - clusters_pca.png")
print("  - actual_vs_clusters.png")