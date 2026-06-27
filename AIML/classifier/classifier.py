import joblib
import re
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Remove special characters
    return text

def train_and_save_model(X_train, y_train, model_path="doc_classifier.pkl"):
    # Clean the training data
    X_cleaned = [clean_text(doc) for doc in X_train]
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7, ngram_range=(1, 2))),
        ('clf', LinearSVC(C=1.0, random_state=42, max_iter=2000)),
    ])
    
    pipeline.fit(X_cleaned, y_train)
    # Save model to disk
    joblib.dump(pipeline, model_path)
    print(f"Model production-saved to {model_path}")

def predict_dispatched(docs, model_path="doc_classifier.pkl"):
    # Load model instantly without retraining
    model = joblib.load(model_path)
    cleaned_docs = [clean_text(d) for d in docs]
    return model.predict(cleaned_docs)