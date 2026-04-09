# importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Loading dataset
df = pd.read_csv("Titanic-Dataset.csv")

# display first rows
print(df.head())

# display basic info
print(df.info())

# Check missing values
print(df.isnull().sum())


# Fill Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with most frequent value
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing)
df.drop('Cabin', axis=1, inplace=True)


# Convert Sex column
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Convert Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])


# Boxplot
sns.boxplot(df['Fare'])
plt.show()

# Remove outliers (IQR method)
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['Fare'] >= Q1 - 1.5*IQR) & (df['Fare'] <= Q3 + 1.5*IQR)]



print("Cleaned Data:")
print(df.head())

# Save cleaned dataset
df.to_csv("cleaned_titanic.csv", index=False)