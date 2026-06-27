import os
import zipfile
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 1. Fetch a sample dataset (20 Newsgroups)
# We will use 4 distinct categories for this demonstration
categories = [
    'alt.atheism',
    'soc.religion.christian',
    'comp.graphics',
    'sci.med'
]

print("Fetching training data...")
newsgroups = fetch_20newsgroups(subset='all', categories=categories, remove=('headers', 'footers', 'quotes'))
X, y = newsgroups.data, newsgroup.target

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create a Pipeline (Text Vectorization + Classifier)
# Pipeline ensures that data transformation steps are safely applied to train and test sets
text_clf = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('clf', LinearSVC(random_state=42)),
])

# 4. Train the model
print("Training the document classifier...")
text_clf.fit(X_train, y_train)

# 5. Evaluate the model
print("\n--- Evaluation Results ---")
predictions = text_clf.predict(X_test)
print(classification_report(y_test, predictions, target_names=newsgroups.target_names))

# 6. Test with custom data
print("\n--- Testing Custom Predictions ---")
custom_docs = [
    "The MRI scan showed no signs of disease or tumor.",
    "Graphics cards are essential for rendering 3D models smoothly.",
    "Discussing the theological differences between various religious texts."
]

custom_preds = text_clf.predict(custom_docs)
for doc, pred in zip(custom_docs, custom_preds):
    print(f"Document: '{doc}' -> Predicted Category: {newsgroups.target_names[pred]}")