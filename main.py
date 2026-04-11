# ============================================================
# CODVEDA INTERNSHIP - LEVEL 1, TASK 1
# Data Cleaning and Preprocessing
# Dataset: House Prediction Data Set (Boston Housing)
# ============================================================

# --- STEP 1: Import Libraries ---
# pandas helps us load and work with data in table format
import pandas as pd

# numpy helps with number operations
import numpy as np

# matplotlib and seaborn are for making charts/visuals
import matplotlib.pyplot as plt
import seaborn as sns


# --- STEP 2: Load the Dataset ---
# We define the column names because the CSV file has no header row
columns = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM',
           'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

# sep=r'\s+' means the values are separated by spaces (not commas)
# skiprows=1 skips the first row since it's data, not a header
df = pd.read_csv('house.csv',
                 sep=r'\s+', names=columns, skiprows=1)

print("=" * 60)
print("STEP 1: Dataset Loaded Successfully")
print("=" * 60)
# .shape tells us (number of rows, number of columns)
print(f"Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns\n")
print("First 5 rows of data:")
print(df.head())  # shows the first 5 rows


# --- STEP 3: Initial Inspection ---
print("\n" + "=" * 60)
print("STEP 2: Initial Data Inspection")
print("=" * 60)

# .dtypes shows the data type of each column (int, float, object/text)
print("\nData Types of Each Column:")
print(df.dtypes)

# .info() gives a quick summary: column names, non-null counts, data types
print("\nDataset Info:")
print(df.info())


# --- STEP 4: Check for Missing Values ---
print("\n" + "=" * 60)
print("STEP 3: Checking for Missing Values")
print("=" * 60)

# .isnull() marks each cell as True if it's empty/missing
# .sum() counts how many True values are in each column
missing_values = df.isnull().sum()
print("\nNumber of missing values per column:")
print(missing_values)

# Calculate the percentage of missing values per column
missing_percent = (df.isnull().sum() / len(df)) * 100
print("\nPercentage of missing values per column:")
print(missing_percent)

# If there are missing values, we handle them
if df.isnull().sum().sum() == 0:
    print("\n✅ No missing values found in this dataset!")
else:
    print("\n⚠️  Missing values found! Handling them now...")
    # For numerical columns, fill missing values with the column median
    # We use median (not mean) because it's less affected by outliers
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"   Filled missing values in '{col}' with median: {median_val}")


# --- STEP 5: Check for and Remove Duplicate Rows ---
print("\n" + "=" * 60)
print("STEP 4: Checking for Duplicate Rows")
print("=" * 60)

# .duplicated() returns True for any row that is an exact copy of another
num_duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows found: {num_duplicates}")

if num_duplicates > 0:
    # .drop_duplicates() removes the duplicate rows
    # keep='first' means we keep the first occurrence
    df = df.drop_duplicates(keep='first')
    print(f"✅ Duplicates removed. New dataset shape: {df.shape}")
else:
    print("✅ No duplicate rows found!")


# --- STEP 6: Check for Outliers ---
print("\n" + "=" * 60)
print("STEP 5: Detecting Outliers (using IQR Method)")
print("=" * 60)

# The IQR (Interquartile Range) method helps find extreme outliers
# Q1 = 25th percentile, Q3 = 75th percentile
# IQR = Q3 - Q1
# Anything below Q1 - 1.5*IQR or above Q3 + 1.5*IQR is an outlier

print("\nOutlier count per column:")
outlier_summary = {}
for col in df.select_dtypes(include=[np.number]).columns:
    Q1 = df[col].quantile(0.25)   # 25th percentile
    Q3 = df[col].quantile(0.75)   # 75th percentile
    IQR = Q3 - Q1                  # Interquartile range
    lower_bound = Q1 - 1.5 * IQR  # Lower limit
    upper_bound = Q3 + 1.5 * IQR  # Upper limit

    # Count how many values fall outside the bounds
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outlier_summary[col] = len(outliers)
    print(f"  {col}: {len(outliers)} outliers")

# Visualize outliers using boxplots
print("\nGenerating boxplot to visualize outliers...")
plt.figure(figsize=(16, 8))
# We select only numeric columns to plot
df.select_dtypes(include=[np.number]).boxplot(rot=45)
plt.title('Boxplot of All Features (Outlier Visualization)', fontsize=14)
plt.tight_layout()
plt.savefig('outlier_boxplot.png')  # save the image
plt.show()
print("✅ Boxplot saved as 'outlier_boxplot.png'")


# --- STEP 7: Check and Fix Data Types ---
print("\n" + "=" * 60)
print("STEP 6: Verifying and Correcting Data Types")
print("=" * 60)

# CHAS should be a category (0 or 1), not a number
# RAD should also be treated as a category (it's an index 1–24)
df['CHAS'] = df['CHAS'].astype(int)   # ensure it's integer
df['RAD'] = df['RAD'].astype(int)     # ensure it's integer

print("\nData types after correction:")
print(df.dtypes)


# --- STEP 8: Summary Statistics ---
print("\n" + "=" * 60)
print("STEP 7: Summary Statistics of Cleaned Data")
print("=" * 60)

# .describe() gives count, mean, std, min, max etc. for all numeric columns
print(df.describe().round(2))


# --- STEP 9: Save the Cleaned Dataset ---
print("\n" + "=" * 60)
print("STEP 8: Saving the Cleaned Dataset")
print("=" * 60)

# Save the cleaned dataset to a new CSV file so we can reuse it in other tasks
df.to_csv('house_data_cleaned.csv', index=False)
# index=False means we don't save the row numbers as a column

print("✅ Cleaned dataset saved as 'house_data_cleaned.csv'")
print(f"\nFinal Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns")
print("\n✅ Task 1 - Data Cleaning and Preprocessing COMPLETE!")


# ============================================================
# CODVEDA INTERNSHIP - LEVEL 1, TASK 2
# Exploratory Data Analysis (EDA)
# Dataset: House Prediction Data Set (Boston Housing)
# ============================================================

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set a nice visual style for all plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)  # default figure size


# --- STEP 2: Load the Cleaned Dataset ---
columns = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM',
           'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

df = pd.read_csv('house.csv', sep=r'\s+', names=columns, skiprows=1)

print("=" * 60)
print("Dataset Loaded Successfully")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("=" * 60)


# ============================================================
# STEP 3: SUMMARY STATISTICS
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)

# .describe() gives us count, mean, std, min, max for every column
stats = df.describe().round(2)
print(stats)

# Let's also calculate mode separately (describe() doesn't include it)
print("\nMode of each column:")
print(df.mode().iloc[0].round(2))  # iloc[0] gets the first mode row

# Median
print("\nMedian of each column:")
print(df.median().round(2))


# ============================================================
# STEP 4: HISTOGRAMS — Distribution of Each Feature
# ============================================================
print("\n" + "=" * 60)
print("Generating Histograms...")
print("=" * 60)

# A histogram shows how values are spread/distributed in each column
# bins=30 means we divide the data into 30 groups
fig, axes = plt.subplots(4, 4, figsize=(18, 14))  # 4 rows x 4 columns grid
axes = axes.flatten()  # flatten to easily loop through

for i, col in enumerate(df.columns):
    axes[i].hist(df[col], bins=30, color='steelblue', edgecolor='white')
    axes[i].set_title(f'Distribution of {col}', fontsize=11)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frequency')

# Hide the last empty subplot (we have 14 columns but 16 subplots)
axes[14].set_visible(False)
axes[15].set_visible(False)

plt.suptitle('Histograms of All Features', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('histograms.png', bbox_inches='tight')
plt.show()
print("✅ Histograms saved as 'histograms.png'")


# ============================================================
# STEP 5: BOXPLOTS — Spread and Outliers of Each Feature
# ============================================================
print("\nGenerating Boxplots...")

# A boxplot shows the median, quartiles, and outliers of each column
# The box = middle 50% of data, the whiskers = range, dots = outliers
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
axes = axes.flatten()

for i, col in enumerate(df.columns):
    axes[i].boxplot(df[col], patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='navy'),
                    medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(f'Boxplot of {col}', fontsize=11)
    axes[i].set_ylabel(col)

axes[14].set_visible(False)
axes[15].set_visible(False)

plt.suptitle('Boxplots of All Features', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('boxplots.png', bbox_inches='tight')
plt.show()
print("✅ Boxplots saved as 'boxplots.png'")


# ============================================================
# STEP 6: SCATTER PLOTS — Relationships with House Price (MEDV)
# ============================================================
print("\nGenerating Scatter Plots vs House Price (MEDV)...")

# A scatter plot shows the relationship between two variables
# Here we check how each feature relates to the house price (MEDV)
# We pick the most meaningful features to plot against MEDV
key_features = ['RM', 'LSTAT', 'CRIM', 'NOX', 'DIS', 'PTRATIO']

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

colors = ['steelblue', 'tomato', 'green', 'purple', 'orange', 'brown']

for i, col in enumerate(key_features):
    axes[i].scatter(df[col], df['MEDV'], alpha=0.5, color=colors[i], edgecolors='white', s=40)
    # alpha=0.5 makes dots semi-transparent so overlapping points are visible
    axes[i].set_xlabel(col, fontsize=12)
    axes[i].set_ylabel('MEDV (House Price)', fontsize=12)
    axes[i].set_title(f'{col} vs House Price', fontsize=13)

plt.suptitle('Feature vs House Price (MEDV) Scatter Plots',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('scatter_plots.png', bbox_inches='tight')
plt.show()
print("✅ Scatter plots saved as 'scatter_plots.png'")


# ============================================================
# STEP 7: CORRELATION MATRIX — How Features Relate to Each Other
# ============================================================
print("\nGenerating Correlation Heatmap...")

# Correlation measures how strongly two variables move together
# Values range from -1 (opposite) to +1 (same direction), 0 = no relation
correlation_matrix = df.corr()

print("\nCorrelation with House Price (MEDV) — sorted:")
print(correlation_matrix['MEDV'].sort_values(ascending=False).round(3))

# Visualize the full correlation matrix as a heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(
    correlation_matrix,
    annot=True,        # show the numbers inside each cell
    fmt='.2f',         # format numbers to 2 decimal places
    cmap='coolwarm',   # red = positive, blue = negative correlation
    linewidths=0.5,
    square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title('Correlation Heatmap of All Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', bbox_inches='tight')
plt.show()
print("✅ Correlation heatmap saved as 'correlation_heatmap.png'")


# ============================================================
# STEP 8: KEY INSIGHTS SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("KEY INSIGHTS FROM EDA")
print("=" * 60)

corr_with_price = correlation_matrix['MEDV'].drop('MEDV').sort_values()

print(f"\n📈 Most POSITIVELY correlated with house price:")
print(f"   {corr_with_price.tail(3).index.tolist()} ")

print(f"\n📉 Most NEGATIVELY correlated with house price:")
print(f"   {corr_with_price.head(3).index.tolist()}")

print(f"\n📊 Average house price (MEDV): ${df['MEDV'].mean():.2f}k")
print(f"📊 Most common number of rooms (RM mode): {df['RM'].mode()[0]:.2f}")
print(f"📊 Average crime rate (CRIM): {df['CRIM'].mean():.4f}")

print("\n✅ Task 2 - Exploratory Data Analysis COMPLETE!")
print("\n4 chart files saved:")
print("  - histograms.png")
print("  - boxplots.png")
print("  - scatter_plots.png")
print("  - correlation_heatmap.png")



# ============================================================
# CODVEDA INTERNSHIP - LEVEL 2, TASK 1
# Regression Analysis — Predicting House Prices
# Dataset: House Prediction Data Set (Boston Housing)
# ============================================================

# --- STEP 1: Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# sklearn is the main machine learning library in Python
from sklearn.model_selection import train_test_split   # splits data into train/test
from sklearn.linear_model import LinearRegression      # the regression model
from sklearn.metrics import mean_squared_error, r2_score  # to evaluate the model
from sklearn.preprocessing import StandardScaler       # to scale/normalize features

# Set visual style
sns.set_theme(style="whitegrid")


# --- STEP 2: Load the Dataset ---
columns = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM',
           'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']

df = pd.read_csv('house.csv', sep=r'\s+', names=columns, skiprows=1)

print("=" * 60)
print("LEVEL 2 - TASK 1: REGRESSION ANALYSIS")
print("=" * 60)
print(f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nTarget variable: MEDV (Median House Price in $1000s)")
print(f"Features used: All other 13 columns")


# --- STEP 3: Prepare Features and Target ---
# X = all the input features (everything except house price)
# y = the target we want to predict (house price = MEDV)
X = df.drop('MEDV', axis=1)  # axis=1 means drop a column (not a row)
y = df['MEDV']

print(f"\nFeature matrix X shape: {X.shape}")
print(f"Target vector y shape: {y.shape}")


# --- STEP 4: Split Data into Training and Testing Sets ---
# We train the model on 80% of the data
# We test it on the remaining 20% to see how well it predicts
# random_state=42 ensures we get the same split every time we run the code
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n" + "=" * 60)
print("STEP 4: Train/Test Split")
print("=" * 60)
print(f"Training set size:  {X_train.shape[0]} rows (80%)")
print(f"Testing set size:   {X_test.shape[0]} rows (20%)")


# --- STEP 5: Feature Scaling ---
# Some columns have very different ranges (e.g. CRIM: 0-89, RM: 3-9)
# Scaling puts all features on the same scale so the model works better
scaler = StandardScaler()

# fit_transform on training data: learns the scale AND applies it
X_train_scaled = scaler.fit_transform(X_train)

# transform on test data: ONLY applies the scale (doesn't re-learn)
# This is important — we must never let test data influence the model
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STEP 5: Feature Scaling Applied (StandardScaler)")
print("=" * 60)
print("All features scaled to mean=0 and standard deviation=1")


# --- STEP 6: Train the Linear Regression Model ---
print("\n" + "=" * 60)
print("STEP 6: Training the Linear Regression Model")
print("=" * 60)

# Create the model
model = LinearRegression()

# .fit() is where the actual "learning" happens
# The model finds the best line/equation to fit the training data
model.fit(X_train_scaled, y_train)

print("✅ Model trained successfully!")

# Show the coefficients (how much each feature affects the price)
coeff_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_.round(3)
}).sort_values('Coefficient', ascending=False)

print("\nFeature Coefficients (impact on house price):")
print(coeff_df.to_string(index=False))
print(f"\nIntercept: {model.intercept_:.3f}")
print("\n(Positive = raises price, Negative = lowers price)")


# --- STEP 7: Make Predictions ---
# Use the trained model to predict house prices on the TEST set
y_pred = model.predict(X_test_scaled)


# --- STEP 8: Evaluate the Model ---
print("\n" + "=" * 60)
print("STEP 7: Model Evaluation")
print("=" * 60)

# R-squared: how well the model explains the variation in house prices
# Range: 0 to 1 — closer to 1 is better
r2 = r2_score(y_test, y_pred)

# Mean Squared Error: average squared difference between actual and predicted
mse = mean_squared_error(y_test, y_pred)

# RMSE: square root of MSE — easier to interpret (same unit as house price)
rmse = np.sqrt(mse)

# Mean Absolute Error: average absolute difference
mae = np.mean(np.abs(y_test - y_pred))

print(f"R-squared (R²):              {r2:.4f}")
print(f"Mean Squared Error (MSE):    {mse:.4f}")
print(f"Root Mean Squared Error:     {rmse:.4f}")
print(f"Mean Absolute Error (MAE):   {mae:.4f}")
print(f"\n📊 Interpretation:")
print(f"   The model explains {r2*100:.1f}% of the variation in house prices.")
print(f"   On average, predictions are off by ${rmse:.2f}k")


# --- STEP 9: Visualizations ---

# --- Plot 1: Actual vs Predicted Prices ---
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='white', s=60)

# Draw a perfect prediction line (where actual = predicted)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val],
         color='red', linewidth=2, linestyle='--', label='Perfect Prediction')

plt.xlabel('Actual House Price ($1000s)', fontsize=13)
plt.ylabel('Predicted House Price ($1000s)', fontsize=13)
plt.title('Actual vs Predicted House Prices', fontsize=15, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', bbox_inches='tight')
plt.show()
print("\n✅ Chart saved: 'actual_vs_predicted.png'")


# --- Plot 2: Residuals Plot ---
# Residuals = difference between actual and predicted
# A good model has residuals randomly scattered around 0
residuals = y_test - y_pred

plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.6, color='tomato', edgecolors='white', s=60)
plt.axhline(y=0, color='black', linewidth=2, linestyle='--')  # horizontal line at 0
plt.xlabel('Predicted House Price ($1000s)', fontsize=13)
plt.ylabel('Residuals (Actual - Predicted)', fontsize=13)
plt.title('Residuals Plot', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('residuals_plot.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'residuals_plot.png'")


# --- Plot 3: Feature Importance (Coefficient Bar Chart) ---
plt.figure(figsize=(12, 7))
colors = ['green' if c > 0 else 'red' for c in coeff_df['Coefficient']]
plt.barh(coeff_df['Feature'], coeff_df['Coefficient'], color=colors, edgecolor='white')
plt.axvline(x=0, color='black', linewidth=1)
plt.xlabel('Coefficient Value', fontsize=13)
plt.title('Feature Coefficients — Impact on House Price\n(Green = raises price, Red = lowers price)',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_coefficients.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'feature_coefficients.png'")


# --- Plot 4: Sample Predictions vs Actual (first 30 test samples) ---
plt.figure(figsize=(14, 6))
x_axis = range(30)
plt.plot(x_axis, y_test.values[:30], marker='o', label='Actual Price',
         color='steelblue', linewidth=2)
plt.plot(x_axis, y_pred[:30], marker='s', label='Predicted Price',
         color='tomato', linewidth=2, linestyle='--')
plt.xlabel('Sample Index', fontsize=13)
plt.ylabel('House Price ($1000s)', fontsize=13)
plt.title('Actual vs Predicted — First 30 Test Samples',
          fontsize=15, fontweight='bold')
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('predictions_sample.png', bbox_inches='tight')
plt.show()
print("✅ Chart saved: 'predictions_sample.png'")


# --- STEP 10: Compare a few actual vs predicted values ---
print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS vs ACTUAL VALUES")
print("=" * 60)
comparison = pd.DataFrame({
    'Actual Price ($1000s)': y_test.values[:10].round(1),
    'Predicted Price ($1000s)': y_pred[:10].round(1),
    'Difference': (y_test.values[:10] - y_pred[:10]).round(1)
})
print(comparison.to_string(index=False))

print("\n✅ Task 1 - Regression Analysis COMPLETE!")
print("\n4 chart files saved:")
print("  - actual_vs_predicted.png")
print("  - residuals_plot.png")
print("  - feature_coefficients.png")
print("  - predictions_sample.png")