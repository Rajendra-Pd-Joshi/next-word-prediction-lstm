import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Next Word Prediction (LSTM)",
    page_icon="🎭",
    layout="centered"
)

# ---------------------------------------------------------
# Load Trained Model & Tokenizer
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model("next_word_lstm.h5")
    with open("tokenizer.pickle", "rb") as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_artifacts()
MAX_SEQUENCE_LEN = model.input_shape[1] + 1

# ---------------------------------------------------------
# Prediction Function
# ---------------------------------------------------------
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text.lower()])[0]

    if not token_list:
        return None

    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding="pre"
    )

    predicted_probs = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted_probs, axis=1)[0]

    return tokenizer.index_word.get(predicted_word_index, None)

# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------
st.title("🎭 Next Word Prediction with LSTM")
st.markdown(
    "Trained on William Shakespeare's ***Hamlet*** using a 2-layer LSTM neural network."
)

input_text = st.text_input(
    "Enter a sequence of words:",
    value="To be or not to",
    placeholder="Type a phrase from Hamlet..."
)

if st.button("Predict Next Word", type="primary"):
    if not input_text.strip():
        st.warning("Please enter at least one word before predicting.")
    else:
        next_word = predict_next_word(model, tokenizer, input_text, MAX_SEQUENCE_LEN)

        if next_word:
            st.success(f"**Predicted Next Word:** `{next_word}`")
            st.info(f"**Completed Phrase:** {input_text.strip()} **{next_word}**")
        else:
            st.error(
                "None of the entered words were found in the *Hamlet* vocabulary. "
                "Try using common words from the play."
            )

with st.sidebar:
    st.header("Sample *Hamlet* Prompts")
    st.markdown(
        """
        Try testing these phrases:
        - `To be or not to`
        - `Something is rotten in the state of`
        - `Give every man thy ear but few thy`
        - `Mar. Horatio saies, 'tis but our`
        - `What is the`
        """
    )
    st.divider()
    st.caption(f"Context Window: **{MAX_SEQUENCE_LEN - 1} tokens**")
    st.caption(f"Vocabulary Size: **{len(tokenizer.word_index) + 1} words**")
