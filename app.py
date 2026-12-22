from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="Guess the Cricketer", page_icon="🏏", initial_sidebar_state="expanded")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


saved = load()
model = saved["model"]
cols = list(saved["features"])

if not hasattr(model, "tree_"):
    st.error("This app needs a DecisionTreeClassifier model (model.joblib).")
    st.stop()

tree = model.tree_

QUESTIONS = {
    "is_indian": "Is the cricketer Indian?",
    "plays_WPL": "Does the cricketer play in the WPL (Women's Premier League)?",
    "is_playing_int": "Is the cricketer still playing international cricket?",
    "is_all_rounder": "Is the cricketer an all-rounder?",
    "fast_bowler": "Is the cricketer a fast bowler?",
    "spin_bowler": "Is the cricketer a spin bowler?",
    "is_wicketkeeper": "Is the cricketer a wicketkeeper?",
    "is_lefty": "Is the cricketer left-handed?",
    "has_won_worldcup": "Has the cricketer won a World Cup?",
    "has_played_mi": "Has the cricketer played for Mumbai Indians?",
    "has_played_csk": "Has the cricketer played for CSK?",
    "has_played_rcb": "Has the cricketer played for RCB?",
    "has_played_gt": "Has the cricketer played for Gujarat Titans?",
    "is_aus": "Is the cricketer Australian?",
    "has_captained": "Has the cricketer captained a national team?",
    "is_opening_batter": "Is the cricketer an opening batter?",
    "is_known_as_king": "Is the cricketer known as the 'King'?",
    "is_known_as_god": "Is the cricketer known as the 'God of Cricket'?",
    "is_known_as_hitman": "Is the cricketer known as the 'Hitman'?",
    "is_known_as_swing_king": "Is the cricketer known as the 'Swing King'?",
    "is_known_as_mr360": "Is the cricketer known as 'Mr. 360'?",
}


def nice(name):
    return str(name).title()


def walk(answers):
    """Follow the tree using the answers so far.
    Returns the leaf reached, or the first node whose question is unanswered."""
    node = 0
    while tree.children_left[node] != -1:
        name = cols[tree.feature[node]]
        if name not in answers:
            break
        if answers[name] <= tree.threshold[node]:
            node = tree.children_left[node]
        else:
            node = tree.children_right[node]
    return node


def reset():
    st.session_state.answers = {}


# ---- Sidebar: list of cricketers the model can guess ----
with st.sidebar:
    st.header("🏏 Choose from these cricketers")
    st.caption(f"Think of any one of these {len(model.classes_)} players and I'll try to guess!")
    st.markdown("\n".join(f"- {nice(n)}" for n in sorted(model.classes_)))

if "answers" not in st.session_state:
    reset()

answers = st.session_state.answers
node = walk(answers)

st.title("🏏 Guess the Cricketer")
st.caption("Think of a cricketer and answer honestly. I will try to guess who it is!")

if tree.children_left[node] != -1:
    # ---- Ask next question ----
    feature = cols[tree.feature[node]]
    st.progress(min(len(answers) / max(model.get_depth(), 1), 1.0))
    st.caption(f"Question {len(answers) + 1}")
    st.subheader(QUESTIONS.get(feature, feature.replace("_", " ").capitalize() + "?"))

    c1, c2, c3 = st.columns(3)
    if c1.button("Yes", use_container_width=True):
        answers[feature] = 1
        st.rerun()
    if c2.button("No", use_container_width=True):
        answers[feature] = 0
        st.rerun()
    if c3.button("Don't know", use_container_width=True):
        answers[feature] = 0.5
        st.rerun()

    if answers:
        st.button("Start over", on_click=reset)
else:
    # ---- Make the guess ----
    probs = tree.value[node][0] / tree.value[node][0].sum()
    top = probs.argsort()[::-1][:3]

    st.subheader(f"🤔 I think it's... {nice(model.classes_[top[0]])}!")
    st.write(f"Confidence: {probs[top[0]] * 100:.0f}%")

    others = [i for i in top[1:] if probs[i] > 0]
    if others:
        st.write("Other possibilities:")
        for i in others:
            st.write(f"- {nice(model.classes_[i])} ({probs[i] * 100:.0f}%)")

    st.button("Play again 🔄", on_click=reset)