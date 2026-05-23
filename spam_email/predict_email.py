import pickle

# ✅ Load Model & Vectorizer
model = pickle.load(open("D:/spam_email/model/spam_classifier.pkl", "rb"))
vectorizer = pickle.load(open("D:/spam_email/model/vectorizer.pkl", "rb"))

# ✅ Get user input
email = input("Enter email text: ")

# ✅ Predict Spam or Ham
email_vector = vectorizer.transform([email])
prediction = model.predict(email_vector)

# ✅ Output Result
print(f"📩 Email: {email} → Prediction: {'Spam' if prediction[0] == 0 else 'Ham'}")
