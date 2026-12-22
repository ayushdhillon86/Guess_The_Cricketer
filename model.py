"""i choosed this model with max_depth = none ,
bcz none krne prr entropy and gini dono se accuracy sabse jyada aai 
baki explaination Q&a.txt mai answer kie hai wo check krlena sir

and fact_sheet.csv wale model mai stratify=y use nhi kia bcz usme 1 player ka 1 hi row hai
and also train test split krke model train krne prr test accuracy "0" ayi bcz model ne wo names pehle dekhe hi nhi 

i removed around 24 rows from the data and added few questions after the survay
jaiswal, shreyas, josh hazelwood, abhishek sharma - removed these players bcz ye confuse kr rhe the model ko
and removed 1 row of tilak verma with dont'know and removed few more player jinke lie response nhi aaye the
"""



import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt



data = pd.read_csv("clean_survey.csv")


cols = [
    "is_indian","plays_WPL","is_playing_int", "is_all_rounder",
    "fast_bowler", "spin_bowler", "is_wicketkeeper", "is_lefty", "has_won_worldcup",
    "has_played_mi", "has_played_csk", "has_played_rcb","has_played_gt","is_aus",
    "has_captained", "is_opening_batter","is_known_as_king","is_known_as_god","is_known_as_hitman","is_known_as_swing_king","is_known_as_mr360"
]


mapping = {"Yes": 1, "No": 0, "Don't know": 0.5}
data[cols] = data[cols].map(lambda x: mapping.get(str(x).strip(), 0.5))


data["names"] = data["names"].str.strip().str.lower()
X = data[cols]
y = data["names"] 



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



# gini and entropy for 3,5,8,none-------
print("criterion  depth   train   test")
for crit in ["gini", "entropy"]:
    for d in [3, 5, 8, None]:
        m = DecisionTreeClassifier(max_depth=d, criterion=crit, random_state=42)
        m.fit(X_train, y_train)
        print(f"{crit:9s}  {str(d):5s}  {m.score(X_train, y_train):.3f}  {m.score(X_test, y_test):.3f}")



# training the model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)


#figure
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



# feature importance
importances = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
print("\nFeature importances:")
print(importances.round(3))


y_pred = model.predict(X_test)


print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 3))
print("Precision:", round(precision_score(y_test, y_pred, average="macro", zero_division=0), 3))
print("Recall   :", round(recall_score(y_test, y_pred, average="macro", zero_division=0), 3))
print("F1       :", round(f1_score(y_test, y_pred, average="macro", zero_division=0), 3))



print("\nPer-cricketer report:")
print(classification_report(y_test, y_pred, zero_division=0))


joblib.dump({"model": model, "features": cols}, "model.joblib")
print("Saved model.joblib")



#play 
def play():
    t = model.tree_
    node = 0
    answers = {"y": 1, "n": 0, "d": 0.5}

    while t.children_left[node] != -1:
        q = cols[t.feature[node]]
        ans = input(f"{q}? (y = yes, n = no, d = don't know): ").strip().lower()
        if ans not in answers:
            print("Please type y, n or d.")
            continue
        if answers[ans] <= t.threshold[node]:
            node = t.children_left[node]
        else:
            node = t.children_right[node]

    guess = model.classes_[t.value[node][0].argmax()]
    print("My guess is:", guess.title())

    # ask to play again
    while True:
        again = input("Do you want to play again? (yes/no): ").strip().lower()
        if again in ("yes", "y"):
            play()
            return
        elif again in ("no", "n"):
            print("Thanks for playing!")
            return
        else:
            print("Please type yes or no.")

play()
