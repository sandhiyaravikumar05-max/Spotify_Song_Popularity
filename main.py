import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# ==============================
# 1. Load Dataset
# ==============================

df = pd.read_csv("spotify.csv")

print("Original Dataset:", df.shape)
print(df.head())


# ==============================
# 2. Data Cleaning
# ==============================

df = df.drop_duplicates()

df = df.dropna(subset=["popularity"])

print("After Cleaning:", df.shape)


# ==============================
# 3. Create Target
# ==============================

# Popularity 60 or above = Popular
# Popularity below 60 = Not Popular

df["target"] = (df["popularity"] >= 60).astype(int)

print("\nTarget Distribution:")
print(df["target"].value_counts())


# ==============================
# 4. Select Features
# ==============================

features = [
    "duration_ms",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature"
]

X = df[features].copy()
y = df["target"]


# ==============================
# 5. Convert Boolean to Integer
# ==============================

X["explicit"] = X["explicit"].astype(int)


# ==============================
# 6. Fill Missing Values
# ==============================

X = X.fillna(X.median())


# ==============================
# 7. Split Dataset
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==============================
# 8. Random Forest Model
# ==============================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


# ==============================
# 9. Train Model
# ==============================

print("\nTraining Random Forest...")

model.fit(X_train, y_train)


# ==============================
# 10. Prediction
# ==============================

y_pred = model.predict(X_test)


# ==============================
# 11. Accuracy
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\nRandom Forest Accuracy: {:.2f}%".format(
    accuracy * 100
))


# ==============================
# 12. Save Model
# ==============================

model_data = {
    "model": model,
    "features": features
}

joblib.dump(
    model_data,
    "spotify_random_forest_model.pkl"
)

print("\nModel saved successfully!")
print("File: spotify_random_forest_model.pkl")