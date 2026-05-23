import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# ✅ Load the trained model and vectorizer
model = pickle.load(open("D:/spam_email/model/spam_classifier.pkl", "rb"))
vectorizer = pickle.load(open("D:/spam_email/model/vectorizer.pkl", "rb"))

# ✅ Test Emails
test_emails = [
    "Give me your bank password",
    "Win a brand new iPhone! Click now to claim your prize.",
    "Hey, can you send me the latest project report?",
    "Your bank account has been compromised. Update immediately!",
]

# ✅ Transform test emails
test_vectors = vectorizer.transform(test_emails)

# ✅ Predict & Print Results
predictions = model.predict(test_vectors)
for email, label in zip(test_emails, predictions):
    print(f"📩 Email: {email} → Prediction: {'Spam' if label == 0 else 'Ham'}")
