import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

# Download stopwords
nltk.download('stopwords')

# Load Dataset
df = pd.read_csv("D:/spam_email/spam.csv", encoding="latin-1")

# Keep only necessary columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']  # Rename columns
df['label'] = df['label'].map({'ham': 0, 'spam': 1})  # Convert labels (0 = ham, 1 = spam)

# Text Cleaning Function
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\W', ' ', text)  # Remove special characters
    text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
    words = text.split()  # Tokenization
    words = [word for word in words if word not in stopwords.words('english')]  # Remove stopwords
    return ' '.join(words)

# Apply Cleaning Function
df['message'] = df['message'].apply(preprocess_text)

# Save Processed Dataset
df.to_csv("D:/spam_email/cleaned_spam.csv", index=False)
print("✅ Preprocessing Complete! Cleaned data saved at: D:/spam_email/cleaned_spam.csv")
