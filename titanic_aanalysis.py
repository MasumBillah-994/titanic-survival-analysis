import pandas as pd
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'train.csv')

df = pd.read_csv(csv_path)

print("=== TITANIC DATA ANALYSIS ===")

print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nMissing Values:")
print(df.isnull().sum())

print("\n" + "="*50)
print("ANALYSIS RESULTS:")
print("="*50)

# 1. Overall Survival Rate
total_passengers = df.shape[0]
survival_rate = (df['Survived'].sum() / total_passengers) * 100
print(f"1. Overall Survival Rate: {survival_rate:.2f}%")

# 2. Survival by Gender
gender_survival = df.groupby('Sex')['Survived'].mean() * 100
print("\n2. Survival Rate by Gender:")
print(gender_survival.round(2))

# 3. Survival by Passenger Class
class_survival = df.groupby('Pclass')['Survived'].mean() * 100
print("\n3. Survival Rate by Passenger Class:")
print(class_survival.round(2))

# 4. Average Age by Survival
age_by_survival = df.groupby('Survived')['Age'].mean()
print("\n4. Average Age:")
print(f"   Survivors: {age_by_survival[1]:.1f} years")
print(f"   Non-Survivors: {age_by_survival[0]:.1f} years")