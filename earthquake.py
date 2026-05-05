# EARTHQUAKE MAGNITUDE PREDICTION

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score


# LOAD DATASET
data = pd.read_csv("dataset.csv")
print(data.head())


# USE SMALLER DATA FOR SPEED
data = data.sample(20000, random_state=42)


# SELECT REQUIRED COLUMNS
data = data[['latitude','longitude','depth','gap','rms','dmin','mag']]


# REMOVE MISSING VALUES
data = data.dropna()


# FILTER MAGNITUDE
data = data[(data["mag"] >= 3) & (data["mag"] <= 10)]


# FEATURES AND TARGET
X = data[['latitude','longitude','depth','gap','rms','dmin']]
y = data['mag']


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# ---------------- MODELS ---------------- #

# RANDOM FOREST
rf = RandomForestRegressor(n_estimators=50)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Random Forest Accuracy (R2):", r2_score(y_test, rf_pred))


# KNN
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

print("KNN Accuracy (R2):", r2_score(y_test, knn_pred))


# DECISION TREE
dt = DecisionTreeRegressor()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print("Decision Tree Accuracy (R2):", r2_score(y_test, dt_pred))


# ---------------- USER INPUT ---------------- #

try:
    print("\nEnter earthquake parameters")

    lat = float(input("Latitude: "))
    lon = float(input("Longitude: "))
    depth = float(input("Depth: "))
    gap = float(input("Gap: "))
    rms = float(input("RMS: "))
    dmin = float(input("Dmin: "))

except ValueError:
    print("❌ Please enter valid numeric values only!")
    exit()


# CONVERT INPUT TO DATAFRAME
new_data = pd.DataFrame([[lat, lon, depth, gap, rms, dmin]],
                        columns=['latitude','longitude','depth','gap','rms','dmin'])


# ---------------- PREDICTIONS ---------------- #

rf_mag = rf.predict(new_data)[0]
knn_mag = knn.predict(new_data)[0]
dt_mag = dt.predict(new_data)[0]


print("\n--- Predicted Magnitudes ---")
print("Random Forest:", round(rf_mag, 2))
print("KNN:", round(knn_mag, 2))
print("Decision Tree:", round(dt_mag, 2))

# ---------------- BEST MODEL SELECTION ---------------- #

# Store accuracy
accuracies = {
    "Random Forest": r2_score(y_test, rf_pred),
    "KNN": r2_score(y_test, knn_pred),
    "Decision Tree": r2_score(y_test, dt_pred)
}

# Find best model
best_model = max(accuracies, key=accuracies.get)

print("\n--- Best Model ---")
print("Best Algorithm:", best_model)
print("Accuracy (R2):", round(accuracies[best_model], 2))


# Show predicted value of best model
if best_model == "Random Forest":
    best_value = rf_mag
elif best_model == "KNN":
    best_value = knn_mag
else:
    best_value = dt_mag

print("Best Predicted Magnitude:", round(best_value, 2))

# ---------------- GRAPH 1 ---------------- #
# Actual vs Predicted (Random Forest)

plt.figure()

plt.scatter(y_test, rf_pred)

# Perfect line
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()])

plt.xlabel("Actual Magnitude")
plt.ylabel("Predicted Magnitude")
plt.title("Actual vs Predicted (Random Forest)")

plt.grid()
plt.show()


# ---------------- GRAPH 2 ---------------- #
# Depth vs Magnitude with user input

plt.figure()

sample_data = data.sample(1000, random_state=42)

plt.scatter(sample_data['depth'], sample_data['mag'])

# Highlight user input (RF prediction)
plt.scatter(depth, rf_mag, marker='x', s=100)

plt.xlabel("Depth")
plt.ylabel("Magnitude")
plt.title("Depth vs Magnitude with Your Input")

plt.grid()
plt.show()
#risk level
print("\n--- Risk Level (Based on Random Forest) ---")

if rf_mag < 4:
    print("Low Risk")
elif rf_mag < 6:
    print("Medium Risk")
else:
    print("High Risk")