from flask import Flask, render_template, request
import pickle

# Load trained model & vectorizer
model = pickle.load(open("D:/spam_email/model/spam_classifier.pkl", "rb"))
vectorizer = pickle.load(open("D:/spam_email/model/vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    email_text = ""

    if request.method == "POST":
        email_text = request.form["email"]
        email_vector = vectorizer.transform([email_text])  # Transform input text
        prediction = model.predict(email_vector)[0]  # Predict spam/ham

    return render_template("index.html", prediction=prediction, email_text=email_text)

if __name__ == "__main__":
    app.run(debug=True)
