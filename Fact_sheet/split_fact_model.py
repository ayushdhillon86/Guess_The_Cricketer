import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("fact_sheet.csv")

cols = [
    "is_indian", "is_women", "is_playing_int", "is_all_rounder",
    "fast_bowler", "spin_bowler", "is_wicketkeeper", "is_lefty", "has_won_worldcup",
    "has_played_mi", "has_played_csk", "has_played_rcb", "has_scored_double_odi_century",
    "has_played_100_test", "has_captained", "is_opening_batter",
]

mapping = {"yes": 1, "no": 0, "don't know": 0.5}
data[cols] = data[cols].apply(
    lambda s: s.map(lambda x: mapping.get(str(x).strip().lower(), 0.5))
)
data["names"] = data["names"].str.strip().str.lower()

X = data[cols]
y = data["names"]

# stratify nahi lagaya, kyunki har naam ki sirf 1 row hai
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Train rows:", len(X_train), " Test rows:", len(X_test))
print("Train accuracy:", round(model.score(X_train, y_train), 3))
print("Test accuracy :", round(accuracy_score(y_test, y_pred), 3))

print("\nreal name -> model prediction")
for actual, guess in zip(y_test, y_pred):
    print(f"{actual} -> {guess}")



    
