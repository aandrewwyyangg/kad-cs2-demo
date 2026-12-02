import json
import math
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CS2 player-map performance", layout="centered")

class_names = ["Poor", "Average", "Good"]

defaults = {"rounds": 24, "kills": 23, "deaths": 13, "assists": 6, "kast": 79.2, "adr": 94.5}
examples = {
    "n1cks (Dust2)": {"rounds": 18, "kills": 15, "deaths": 8, "assists": 6, "kast": 88.9, "adr": 83.6},
    "maxoff (Dust2)": {"rounds": 18, "kills": 6, "deaths": 13, "assists": 4, "kast": 66.7, "adr": 40.5},
}


@st.cache_data
def load_model():
    model_path = Path(__file__).with_name("model.json")
    return json.loads(model_path.read_text(encoding="utf-8"))


def predict_bands(features, model):
    standardized = [
        (value - mean) / scale
        for value, mean, scale in zip(features, model["means"], model["scales"])
    ]
    scores = [
        sum(weight * value for weight, value in zip(weights, standardized)) + intercept
        for weights, intercept in zip(model["coefficients"], model["intercepts"])
    ]
    highest_score = max(scores)
    exp_scores = [math.exp(score - highest_score) for score in scores]
    total = sum(exp_scores)
    return dict(zip(model["classes"], (score / total for score in exp_scores)))


def load_example(name):
    st.session_state.update(examples[name])


model = load_model()
train_rows = model["training_rows"]
train_matches = model["training_matches"]
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

st.title("CS2 player-map performance")
st.write(
    "Enter one player's statistics for one map. The model predicts the HLTV Rating 3.0 "
    "band: Poor (below 0.80), Average (0.80 to below 1.20), or Good (1.20 or higher)."
)

example_columns = st.columns(len(examples))
for column, name in zip(example_columns, examples):
    column.button(f"Load {name}", on_click=load_example, args=(name,), width="stretch")

with st.form("player_map"):
    left, right = st.columns(2)
    left.number_input("Total rounds", min_value=1, step=1, key="rounds")
    right.number_input("Kills", min_value=0, step=1, key="kills")
    left.number_input("Deaths", min_value=0, step=1, key="deaths")
    right.number_input("Assists", min_value=0, step=1, key="assists")
    left.number_input("KAST (%)", min_value=0.0, max_value=100.0, step=0.1, format="%.1f", key="kast")
    right.number_input("ADR", min_value=0.0, step=0.1, format="%.1f", key="adr")
    submitted = st.form_submit_button("Predict rating band", type="primary")

if submitted:
    rounds = st.session_state["rounds"]
    features = [
        st.session_state["kills"] / rounds,
        st.session_state["deaths"] / rounds,
        st.session_state["assists"] / rounds,
        st.session_state["adr"],
        st.session_state["kast"],
    ]
    probabilities = predict_bands(features, model)
    band = max(probabilities, key=probabilities.get)

    st.subheader(f"Predicted band: {band}")
    st.dataframe(
        {
            "Rating band": class_names,
            "Probability": [f"{probabilities[name]:.1%}" for name in class_names],
        },
        hide_index=True,
    )

st.caption(
    f"Logistic regression, the classifier selected by cross-validation in the team notebook, "
    f"trained on {train_rows} player-maps from {train_matches} matches with official "
    "HLTV Rating 3.0 labels. Team KAD, I320D Applied Machine Learning."
)
