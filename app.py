from flask import Flask, render_template, request
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords (only first time)
nltk.download('stopwords')

app = Flask(__name__)

# Load trained CNN model
model = tf.keras.models.load_model("saved_model/cnn_model.keras")

# Load tokenizer
with open("saved_model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_SEQUENCE_LENGTH = 200

# Text cleaning function (same logic used in training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']

    print("Original Review:", review)

    cleaned = clean_text(review)
    print("Cleaned Review:", cleaned)

    sequence = tokenizer.texts_to_sequences([cleaned])
    print("Sequence:", sequence)

    padded = pad_sequences(sequence, maxlen=MAX_SEQUENCE_LENGTH)
    print("Padded:", padded)

    prediction = model.predict(padded)[0][0]
    print("Prediction value:", prediction)

    sentiment = "Positive 😊" if prediction > 0.5 else "Negative 😞"
    confidence = round(float(prediction) * 100, 2)

    return render_template("index.html", prediction_text=sentiment, confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)
