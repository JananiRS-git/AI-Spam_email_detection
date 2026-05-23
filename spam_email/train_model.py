import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# ✅ Load the dataset with correct encoding
df = pd.read_csv("D:/spam_email/spam.csv", encoding='latin1')

# ✅ Print column names to identify the correct ones
print("Columns in dataset:", df.columns)

# ✅ Select the correct columns (adjust based on actual column names in your CSV)
df = df.iloc[:, [0, 1]]  # Selecting only the first two columns (label and message)
df.columns = ['label', 'message']  # Renaming them correctly

# ✅ Display first few rows to verify correct structure
print(df.head())

# ✅ Ensure correct spam/ham label distribution
print("Label distribution before mapping:", df['label'].value_counts())

# ✅ Convert labels: 'spam' → 1, 'ham' → 0
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# ✅ Drop missing values if any
df.dropna(inplace=True)

# ✅ Feature extraction using TF-IDF (Using bigrams & trigrams to capture key spam phrases)
vectorizer = TfidfVectorizer(ngram_range=(1, 3), stop_words='english')
X = vectorizer.fit_transform(df['message']).toarray()
y = df['label'].values  # Labels (0 = Ham, 1 = Spam)

# ✅ Split dataset into training & testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train Naïve Bayes model with optimized sensitivity (alpha=0.3)
model = MultinomialNB(alpha=0.3)
model.fit(X_train, y_train)

# ✅ Evaluate model performance
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# ✅ Save trained model & vectorizer for later use
pickle.dump(model, open("D:/spam_email/model/spam_classifier.pkl", "wb"))
pickle.dump(vectorizer, open("D:/spam_email/model/vectorizer.pkl", "wb"))

print("✅ Model training complete. Saved as spam_classifier.pkl")

# ✅ Test with Sample Emails
test_emails = ["Give me your bank password", "Your bank account has been compromised. Update immediately!"]
test_vectors = vectorizer.transform(test_emails)
predictions = model.predict(test_vectors)

print("\n🔍 Sample Test Results:")
for email, pred in zip(test_emails, predictions):
    print(f"📩 Email: {email} → Prediction: {'Spam' if pred == 0 else 'Ham'}")
