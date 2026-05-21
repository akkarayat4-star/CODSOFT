import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
colors = ['red', 'blue', 'green', 'orange', 'purple']


# Load Dataset
df = pd.read_csv("Advertising.csv")

# Show First 5 Rows
print(df.head())

# Dataset Information
print(df.info())

# Dataset Statistics
print(df.describe())

# TV vs Sales Graph
plt.bar(df['TV'][:5], df['Sales'][:5], color=colors)
plt.title("TV Advertising vs Sales")
plt.xlabel("TV Budget")
plt.ylabel("Sales")
plt.show()

# Radio vs Sales Graph
plt.bar(df['Radio'][:5], df['Sales'][:5], color=colors)
plt.title("Radio Advertising vs Sales")
plt.xlabel("Radio Budget")
plt.ylabel("Sales")
plt.show()

# Newspaper vs Sales Graph
plt.bar(df['Newspaper'][:5], df['Sales'][:5], color=colors)
plt.title("Newspaper Advertising vs Sales")
plt.xlabel("Newspaper Budget")
plt.ylabel("Sales")
plt.show()

# Input Features
X = df[['TV', 'Radio', 'Newspaper']]

# Output Feature
y = df['Sales']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

print("Model Trained Successfully")

# Prediction
prediction = model.predict([[200, 40, 50]])

print("Predicted Sales:", prediction)