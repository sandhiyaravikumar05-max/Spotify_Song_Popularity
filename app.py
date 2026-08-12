import streamlit as st
import pandas as pd
import joblib

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_FILE = "spotify_random_forest_model.pkl"

try:
    loaded_model = joblib.load(MODEL_FILE)

    # If model was saved as dictionary
    if isinstance(loaded_model, dict):
        model = loaded_model["model"]
        features = loaded_model["features"]

    # If model was saved directly
    else:
        model = loaded_model

        # Features used while training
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

except FileNotFoundError:
    st.error(
        "❌ spotify_random_forest_model.pkl not found!"
    )
    st.stop()

except Exception as e:
    st.error("❌ Error loading model:")
    st.error(str(e))
    st.stop()


# ==========================================
# PAGE
# ==========================================

st.set_page_config(
    page_title="Spotify Popularity Prediction",
    page_icon="🎵"
)

st.title("🎵 Spotify Song Popularity Prediction")

st.write(
    "Predict whether a Spotify song is Popular or Not Popular "
    "using Random Forest."
)

st.divider()


# ==========================================
# INPUTS
# ==========================================

st.subheader("🎶 Song Features")


duration_ms = st.number_input(
    "Duration (milliseconds)",
    min_value=0.0,
    value=200000.0
)

explicit = st.selectbox(
    "Explicit",
    [False, True]
)

danceability = st.number_input(
    "Danceability",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

energy = st.number_input(
    "Energy",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

key = st.number_input(
    "Key",
    min_value=0,
    max_value=11,
    value=5,
    step=1
)

loudness = st.number_input(
    "Loudness",
    min_value=-60.0,
    max_value=5.0,
    value=-6.0
)

mode = st.selectbox(
    "Mode",
    [0, 1]
)

speechiness = st.number_input(
    "Speechiness",
    min_value=0.0,
    max_value=1.0,
    value=0.05
)

acousticness = st.number_input(
    "Acousticness",
    min_value=0.0,
    max_value=1.0,
    value=0.3
)

instrumentalness = st.number_input(
    "Instrumentalness",
    min_value=0.0,
    max_value=1.0,
    value=0.0
)

liveness = st.number_input(
    "Liveness",
    min_value=0.0,
    max_value=1.0,
    value=0.2
)

valence = st.number_input(
    "Valence",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

tempo = st.number_input(
    "Tempo",
    min_value=0.0,
    max_value=250.0,
    value=120.0
)

time_signature = st.number_input(
    "Time Signature",
    min_value=1,
    max_value=7,
    value=4,
    step=1
)


# ==========================================
# PREDICTION
# ==========================================

st.divider()

if st.button("🎯 Predict Popularity"):

    try:

        # Create input
        input_data = pd.DataFrame({
            "duration_ms": [duration_ms],
            "explicit": [int(explicit)],
            "danceability": [danceability],
            "energy": [energy],
            "key": [key],
            "loudness": [loudness],
            "mode": [mode],
            "speechiness": [speechiness],
            "acousticness": [acousticness],
            "instrumentalness": [instrumentalness],
            "liveness": [liveness],
            "valence": [valence],
            "tempo": [tempo],
            "time_signature": [time_signature]
        })

        # Make sure columns match training
        input_data = input_data[features]

        # Prediction
        prediction = model.predict(input_data)[0]

        st.divider()

        if int(prediction) == 1:

            st.success(
                "🎉 POPULAR SONG"
            )

        else:

            st.warning(
                "😐 NOT POPULAR SONG"
            )


        # Confidence
        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(input_data)

            confidence = max(probability[0]) * 100

            st.info(
                f"🎯 Confidence: {confidence:.2f}%"
            )


    except Exception as e:

        st.error("❌ Prediction Error")

        st.code(str(e))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "🎵 Spotify Song Popularity Prediction | Random Forest"
)