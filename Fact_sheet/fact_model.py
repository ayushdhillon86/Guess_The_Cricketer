import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt



data = pd.read_csv("fact_sheet.csv")


cols = [
    "is_indian","is_women","is_playing_int", "is_all_rounder",
    "fast_bowler", "spin_bowler", "is_wicketkeeper", "is_lefty", "has_won_worldcup",
    "has_played_mi", "has_played_csk", "has_played_rcb","has_scored_double_odi_century","has_played_100_test",
    "has_captained", "is_opening_batter"
]


mapping = {"yes": 1, "no": 0}
data[cols] = data[cols].map(lambda x: mapping.get(str(x).strip(), 0.5))

data["names"] = data["names"].str.strip().str.lower()
X = data[cols]
y = data["names"] 


# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )


# print("criterion  depth   train   test")
# for crit in ["gini", "entropy"]:
#     for d in [3, 5, 8, None]:
#         m = DecisionTreeClassifier(max_depth=d, criterion=crit, random_state=42)
#         m.fit(X_train, y_train)
#         print(f"{crit:9s}  {str(d):5s}  {m.score(X_train, y_train):.3f}  {m.score(X_test, y_test):.3f}")


model = DecisionTreeClassifier(criterion="entropy",random_state=42)
model.fit(X, y)

print("Training accuracy:", model.score(X, y))
print("Depth:", model.get_depth())



# figure
plt.figure(figsize=(22, 10))
plot_tree(
    model,
    max_depth=3,
    feature_names=cols,
    class_names=list(model.classes_),
    filled=True,
    fontsize=8,
)
plt.savefig("tree_top3.png", dpi=150, bbox_inches="tight")
plt.show()


#feature importance
importances = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
print("\nFeature importances:")
print(importances.round(3))


