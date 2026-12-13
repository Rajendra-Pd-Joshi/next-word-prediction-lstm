# 🎭 End-to-End Next Word Prediction using LSTM

An end-to-end Deep Learning NLP project that predicts the next word in a sequence using a stacked **2-layer Long Short-Term Memory (LSTM)** network trained on William Shakespeare's ***Hamlet*** (`nltk.corpus.gutenberg`), deployed as an interactive **Streamlit** web application.

---

## 📌 Project Overview

Next-word prediction frames text generation as a multi-class classification problem over the corpus vocabulary. Given an input sequence of tokens, the neural network learns semantic word representations and sequential dependencies to output the most probable next token.

### Key Pipeline Stages
1. **Data Collection:** Loaded `shakespeare-hamlet.txt` from NLTK's Gutenberg corpus.
2. **Text Preprocessing & Tokenization:** Lowercased the text, fitted a Keras `Tokenizer`, and generated cumulative n-gram sequences line by line.
3. **Padding & Encoding:** Applied pre-padding (`pad_sequences(..., padding='pre')`) to uniform length (`max_sequence_len`), separated predictors (`X`) and labels (`y`), one-hot encoded `y`, and performed an 80/20 train-test split.
4. **Deep Learning Model:**
   - `Embedding` layer (`output_dim=100`)
   - `LSTM(150, return_sequences=True)`
   - `Dropout(0.2)`
   - `LSTM(100)`
   - `Dense(total_words, activation='softmax')`
   - Compiled with `categorical_crossentropy` loss and `adam` optimizer, trained with `EarlyStopping`.
5. **Real-Time Deployment:** Built a Streamlit web app (`app.py`) loading `next_word_lstm.h5` and `tokenizer.pickle` for live inference.

---

## 📂 Repository Structure

```text
├── app.py                     # Streamlit web application for real-time prediction
├── next_word_prediction.ipynb # End-to-end Colab notebook (data prep, training, evaluation)
├── next_word_lstm.h5          # Trained 2-layer LSTM model weights & architecture
├── tokenizer.pickle           # Fitted Keras Tokenizer word-to-index mapping
├── requirements.txt           # Project dependencies
├── .gitignore                 # Ignored files and cache directories
└── README.md                  # Project documentation
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Streamlit Cloud Deployment

1. Push/upload `app.py`, `next_word_lstm.h5`, `tokenizer.pickle`, and `requirements.txt` to your GitHub repository.
2. Go to [share.streamlit.io](https://streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy!**
