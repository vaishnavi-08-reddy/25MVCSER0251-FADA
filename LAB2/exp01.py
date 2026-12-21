import pandas as pd
import numpy as np

# Step 1: Load the dataset
df = pd.read_csv("titanic.csv")

print("Original Dataset:")
print(df.head())

# Step 2: Inspect the dataset structure
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)

df['Fare'] = df['Fare'].fillna(df['Fare'].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Step 4: Remove duplicate records
print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates After Cleaning:", df.duplicated().sum())

# Step 5: Correct data types
df['Age'] = df['Age'].astype(float)
df['Fare'] = df['Fare'].astype(float)
df['Pclass'] = df['Pclass'].astype(int)

print("\nUpdated Data Types:")
print(df.dtypes)

# Step 6: Filter the data
print("\nPassengers above 18 years:")
adults = df[df['Age'] > 18]
print(adults[['Name', 'Age', 'Fare']].head())

# Step 7: Sort the data
print("\nPassengers sorted by Fare:")
sorted_data = df.sort_values(
    by='Fare', ascending=False
)
print(sorted_data[['Name', 'Fare']].head())

# Step 8: Group and Aggregate the data
print("\nAverage Fare by Passenger Class:")
grouped_data = df.groupby('Pclass')['Fare'].mean()
print(grouped_data)

print("\nPassenger Count by Class:")
print(df.groupby('Pclass').size())

# Step 9: NumPy Vectorized Calculation
numbers = np.array([10, 20, 30, 40, 50])

vectorized_result = numbers * 2

print("\nNumPy Vectorized Result:")
print(vectorized_result)

# Step 10: Equivalent Python Loop
loop_result = []

for num in numbers:
    loop_result.append(num * 2)

print("\nPython Loop Result:")
print(loop_result)

# Step 11: Compare both results
print("\nComparison:")
print("Both results are equal:",
      np.array_equal(vectorized_result, loop_result))