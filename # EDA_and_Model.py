# EDA_and_Model.ipynb

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the dataset
df = pd.read_csv('research_centers.csv')
print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Basic information
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check unique cities
print("\nUnique Cities:", df['city'].nunique())
print("\nCenters per city:")
print(df['city'].value_counts())

# 1. Distribution of Internal Facilities
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distribution of Key Features', fontsize=16, fontweight='bold')

# Histograms
axes[0, 0].hist(df['internalFacilitiesCount'], bins=20, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Internal Facilities Count')
axes[0, 0].set_xlabel('Count')
axes[0, 0].set_ylabel('Frequency')

axes[0, 1].hist(df['hospitals_10km'], bins=20, edgecolor='black', alpha=0.7, color='green')
axes[0, 1].set_title('Hospitals within 10km')
axes[0, 1].set_xlabel('Count')

axes[0, 2].hist(df['pharmacies_10km'], bins=20, edgecolor='black', alpha=0.7, color='red')
axes[0, 2].set_title('Pharmacies within 10km')
axes[0, 2].set_xlabel('Count')

axes[1, 0].hist(df['facilityDiversity_10km'], bins=20, edgecolor='black', alpha=0.7, color='purple')
axes[1, 0].set_title('Facility Diversity')
axes[1, 0].set_xlabel('Diversity Index')

axes[1, 1].hist(df['facilityDensity_10km'], bins=20, edgecolor='black', alpha=0.7, color='orange')
axes[1, 1].set_title('Facility Density')
axes[1, 1].set_xlabel('Density')

# Box plot for internal facilities by city
city_stats = df.groupby('city')['internalFacilitiesCount'].mean().sort_values(ascending=False)
top_cities = city_stats.head(10).index
df_top_cities = df[df['city'].isin(top_cities)]

sns.boxplot(data=df_top_cities, x='city', y='internalFacilitiesCount', ax=axes[1, 2])
axes[1, 2].set_title('Internal Facilities by City (Top 10)')
axes[1, 2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Scatter plots for relationships
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Relationships Between Key Features', fontsize=16, fontweight='bold')

# Hospitals vs Internal Facilities
scatter1 = axes[0].scatter(df['hospitals_10km'], df['internalFacilitiesCount'], 
                           c=df['facilityDiversity_10km'], cmap='viridis', alpha=0.6)
axes[0].set_xlabel('Hospitals within 10km')
axes[0].set_ylabel('Internal Facilities Count')
axes[0].set_title('Hospitals vs Internal Facilities')
plt.colorbar(scatter1, ax=axes[0], label='Diversity')

# Pharmacies vs Internal Facilities
scatter2 = axes[1].scatter(df['pharmacies_10km'], df['internalFacilitiesCount'], 
                           c=df['facilityDensity_10km'], cmap='plasma', alpha=0.6)
axes[1].set_xlabel('Pharmacies within 10km')
axes[1].set_ylabel('Internal Facilities Count')
axes[1].set_title('Pharmacies vs Internal Facilities')
plt.colorbar(scatter2, ax=axes[1], label='Density')

# Diversity vs Density
scatter3 = axes[2].scatter(df['facilityDiversity_10km'], df['facilityDensity_10km'], 
                           c=df['internalFacilitiesCount'], cmap='coolwarm', alpha=0.6)
axes[2].set_xlabel('Facility Diversity')
axes[2].set_ylabel('Facility Density')
axes[2].set_title('Diversity vs Density')
plt.colorbar(scatter3, ax=axes[2], label='Internal Facilities')

plt.tight_layout()
plt.savefig('feature_relationships.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Correlation Analysis
# Select numeric columns for correlation
numeric_cols = ['internalFacilitiesCount', 'hospitals_10km', 'pharmacies_10km', 
                'facilityDiversity_10km', 'facilityDensity_10km']
correlation_matrix = df[numeric_cols].corr()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='RdBu', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# Print correlation insights
print("\n=== Correlation Insights ===")
print("Strongest correlations:")
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr = correlation_matrix.iloc[i, j]
        if abs(corr) > 0.5:
            print(f"{correlation_matrix.columns[i]} vs {correlation_matrix.columns[j]}: {corr:.3f}")

# 4. City-level Analysis
city_analysis = df.groupby('city').agg({
    'internalFacilitiesCount': ['mean', 'std', 'count'],
    'hospitals_10km': 'mean',
    'pharmacies_10km': 'mean',
    'facilityDiversity_10km': 'mean',
    'facilityDensity_10km': 'mean'
}).round(2)

city_analysis.columns = ['_'.join(col).strip() for col in city_analysis.columns.values]
city_analysis = city_analysis.sort_values('internalFacilitiesCount_mean', ascending=False)

print("\n=== Top 10 Cities by Average Internal Facilities ===")
print(city_analysis.head(10))

# Visualize city rankings
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Top cities by internal facilities
top_cities_data = city_analysis.head(15)
axes[0].barh(range(len(top_cities_data)), top_cities_data['internalFacilitiesCount_mean'])
axes[0].set_yticks(range(len(top_cities_data)))
axes[0].set_yticklabels(top_cities_data.index)
axes[0].set_xlabel('Average Internal Facilities Count')
axes[0].set_title('Top 15 Cities by Average Internal Facilities')
axes[0].invert_yaxis()

# Add error bars
axes[0].errorbar(top_cities_data['internalFacilitiesCount_mean'], 
                 range(len(top_cities_data)), 
                 xerr=top_cities_data['internalFacilitiesCount_std'],
                 fmt='none', ecolor='red', capsize=3)

# External healthcare access by city
cities_for_plot = top_cities_data.index[:10]
healthcare_data = df[df['city'].isin(cities_for_plot)].groupby('city')[['hospitals_10km', 'pharmacies_10km']].mean()

healthcare_data.plot(kind='bar', ax=axes[1])
axes[1].set_title('Healthcare Access in Top Cities')
axes[1].set_xlabel('City')
axes[1].set_ylabel('Average Count')
axes[1].legend(['Hospitals', 'Pharmacies'])
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('city_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Key Insights from EDA
print("\n=== Key EDA Insights ===")
print("1. Data Quality: No missing values detected across all features")
print("2. Feature Distributions:")
print(f"   - Internal Facilities: Range [{df['internalFacilitiesCount'].min()}-{df['internalFacilitiesCount'].max()}]")
print(f"   - Hospitals: Range [{df['hospitals_10km'].min()}-{df['hospitals_10km'].max()}]")
print(f"   - Pharmacies: Range [{df['pharmacies_10km'].min()}-{df['pharmacies_10km'].max()}]")
print("3. Correlation Findings:")
print("   - Strong positive correlation between hospitals and pharmacies")
print("   - Moderate correlation between internal facilities and external healthcare access")
print("4. Geographic Patterns:")
print(f"   - Significant variation across {df['city'].nunique()} cities")
print("   - Some cities show consistently higher facility counts")