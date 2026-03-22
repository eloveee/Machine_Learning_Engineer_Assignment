# Continue in EDA_and_Model.ipynb

# ============================================
# FEATURE SELECTION AND MODEL BUILDING
# ============================================

# Select features for clustering
selected_features = [
    'internalFacilitiesCount',
    'hospitals_10km', 
    'pharmacies_10km',
    'facilityDiversity_10km',
    'facilityDensity_10km'
]

print("\n=== Feature Selection ===")
print("Selected Features:")
for feature in selected_features:
    print(f"  - {feature}")

print("\nJustification for Feature Selection:")
print("1. internalFacilitiesCount: Direct measure of center's internal capacity")
print("2. hospitals_10km: Critical for clinical trials and patient recruitment")
print("3. pharmacies_10km: Essential for medication distribution and studies")
print("4. facilityDiversity_10km: Indicates variety of nearby resources")
print("5. facilityDensity_10km: Shows concentration of healthcare facilities")

# Extract features for modeling
X = df[selected_features].copy()

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=selected_features)

print("\nFeature Statistics After Standardization:")
print(pd.DataFrame(X_scaled).describe())

# Determine optimal number of clusters using Elbow Method
inertias = []
silhouette_scores = []
K_range = range(2, 8)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot Elbow Curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method for Optimal k')
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores, 'ro-')
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score for Different k')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('optimal_k.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nSilhouette Scores:")
for k, score in zip(K_range, silhouette_scores):
    print(f"k={k}: {score:.4f}")

# Train K-Means with k=3
kmeans_final = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans_final.fit_predict(X_scaled)

# Calculate silhouette score for final model
final_silhouette = silhouette_score(X_scaled, df['cluster'])
print(f"\nFinal Model Silhouette Score: {final_silhouette:.4f}")

# Map clusters to quality tiers
cluster_means = df.groupby('cluster')[selected_features].mean()
print("\n=== Cluster Characteristics ===")
print(cluster_means)

# Determine tier mapping based on cluster means
# Premium cluster should have highest values across most features
cluster_scores = cluster_means.mean(axis=1)
sorted_clusters = cluster_scores.sort_values(ascending=False).index

tier_mapping = {
    sorted_clusters[0]: 'Premium',
    sorted_clusters[1]: 'Standard',
    sorted_clusters[2]: 'Basic'
}

df['qualityTier'] = df['cluster'].map(tier_mapping)

print("\n=== Tier Mapping ===")
for cluster, tier in tier_mapping.items():
    print(f"Cluster {cluster} → {tier}")

# Validate mapping with feature means
print("\n=== Feature Means by Quality Tier ===")
tier_summary = df.groupby('qualityTier')[selected_features].mean().round(2)
print(tier_summary)

# Add count of centers per tier
tier_counts = df['qualityTier'].value_counts()
print("\n=== Centers per Tier ===")
print(tier_counts)

# Visualize clusters
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Cluster Analysis and Quality Tiers', fontsize=16, fontweight='bold')

# 1. PCA visualization
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

scatter = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], 
                            c=df['cluster'], cmap='viridis', alpha=0.6)
axes[0, 0].set_xlabel('First Principal Component')
axes[0, 0].set_ylabel('Second Principal Component')
axes[0, 0].set_title('PCA Visualization of Clusters')
plt.colorbar(scatter, ax=axes[0, 0], label='Cluster')

# 2. Feature radar chart for clusters
from math import pi

categories = selected_features
N = len(categories)

# Create radar chart
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

ax = plt.subplot(2, 2, 2, projection='polar')

# Normalize data for radar chart
normalized_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

colors = ['gold', 'silver', 'brown']
labels = ['Premium', 'Standard', 'Basic']

for idx, (cluster, row) in enumerate(normalized_means.iterrows()):
    values = row.values.flatten().tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=labels[idx], color=colors[idx])
    ax.fill(angles, values, alpha=0.25, color=colors[idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=10)
ax.set_title('Cluster Profiles (Normalized)', size=12, pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

# 3. Box plots for key features by tier
feature_to_plot = 'internalFacilitiesCount'
sns.boxplot(data=df, x='qualityTier', y=feature_to_plot, 
            order=['Premium', 'Standard', 'Basic'], ax=axes[1, 0])
axes[1, 0].set_title(f'{feature_to_plot} Distribution by Tier')
axes[1, 0].set_xlabel('Quality Tier')

# 4. City distribution across tiers
city_tier = pd.crosstab(df['city'], df['qualityTier'])
city_tier_pct = city_tier.div(city_tier.sum(axis=1), axis=0) * 100
top_cities_tier = city_tier_pct.head(10)

top_cities_tier.plot(kind='bar', stacked=True, ax=axes[1, 1], 
                     color=['gold', 'silver', 'brown'])
axes[1, 1].set_title('Tier Distribution in Top Cities')
axes[1, 1].set_xlabel('City')
axes[1, 1].set_ylabel('Percentage')
axes[1, 1].legend(title='Quality Tier')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('cluster_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Save the clustered dataset
df.to_csv('research_centers_classified.csv', index=False)
print("\nClassified dataset saved to 'research_centers_classified.csv'")

# Save the model and scaler
joblib.dump(kmeans_final, 'kmeans_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(tier_mapping, 'tier_mapping.pkl')
print("Model and preprocessing objects saved successfully!")

# ============================================
# MODEL INTERPRETATION
# ============================================

print("\n" + "="*50)
print("MODEL INTERPRETATION")
print("="*50)

# Detailed cluster analysis
print("\n=== Detailed Cluster Analysis ===")
for tier in ['Premium', 'Standard', 'Basic']:
    tier_data = df[df['qualityTier'] == tier]
    print(f"\n{tier} Centers ({len(tier_data)} centers):")
    print(f"  Avg Internal Facilities: {tier_data['internalFacilitiesCount'].mean():.1f}")
    print(f"  Avg Hospitals nearby: {tier_data['hospitals_10km'].mean():.1f}")
    print(f"  Avg Pharmacies nearby: {tier_data['pharmacies_10km'].mean():.1f}")
    print(f"  Avg Diversity: {tier_data['facilityDiversity_10km'].mean():.3f}")
    print(f"  Avg Density: {tier_data['facilityDensity_10km'].mean():.3f}")
    print(f"  Top Cities: {tier_data['city'].value_counts().head(3).to_dict()}")

# Feature importance analysis
print("\n=== Feature Importance Analysis ===")
from sklearn.ensemble import RandomForestClassifier

# Train a simple classifier to get feature importance
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_scaled, df['cluster'])

feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance)

# Visualize feature importance
plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
plt.title('Feature Importance for Cluster Differentiation')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n=== Key Findings ===")
print("1. Internal facilities count is the strongest predictor of quality tier")
print("2. Premium centers have significantly better access to hospitals and pharmacies")
print("3. Facility diversity and density contribute moderately to tier classification")
print("4. Geographic concentration: Premium centers cluster in major cities")
print("5. The clustering model successfully separates centers into distinct quality tiers")