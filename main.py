import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

# Read data
file_path = 'Task 3 and 4_Loan_Data.csv'
df = pd.read_csv(file_path)

FICO_COLUMN = 'fico_score'  # Column name representing FICO score
TARGET_COLUMN = 'default'   # Column name indicating whether there is a default

# Filter out missing values
df_clean = df.dropna(subset=[FICO_COLUMN, TARGET_COLUMN])

X = df_clean[[FICO_COLUMN]]
y = df_clean[TARGET_COLUMN]

# Using decision trees to find the optimal binning boundaries
num_buckets = 5
tree_model = DecisionTreeClassifier(criterion='entropy', max_leaf_nodes=num_buckets, random_state=42)
tree_model.fit(X, y)

# Extract the best split point found by the decision tree
thresholds = tree_model.tree_.threshold
# Filter out useless thresholds of leaf nodes (-2) and sort
split_points = sorted([int(t) for t in thresholds if t != -2])

# Add the upper and lower bounds of the FICO score (300 and 850) to form complete bucket boundaries
bucket_boundaries = [300] + split_points + [850]
bucket_boundaries = sorted(list(set(bucket_boundaries)))

print(f"Optimal bin boundaries (optimizing log-likelihood) for {num_buckets} buckets are: {bucket_boundaries}")

# Map the original data based on the found boundaries
df_clean['FICO_Bucket'] = pd.cut(df_clean[FICO_COLUMN], 
                                 bins=bucket_boundaries, 
                                 include_lowest=True)


# Verification result: Check the default rate in each bucket
bucket_summary = df_clean.groupby('FICO_Bucket', observed=False).agg(
    Total_Customers=(TARGET_COLUMN, 'count'),
    Defaults=(TARGET_COLUMN, 'sum')
)

bucket_summary['Probability_of_Default_PD'] = bucket_summary['Defaults'] / bucket_summary['Total_Customers']

print("\n--- Bucketing Results and Probability of Default (PD) ---")
print(bucket_summary)