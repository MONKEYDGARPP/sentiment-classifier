
import nltk
import pandas as pd

from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Download and load a larger real-world dataset
# --------------------------------------------------

nltk.download("movie_reviews", quiet=True)

reviews = []
sentiments = []

for category in movie_reviews.categories():

    for file_id in movie_reviews.fileids(category):

        review = movie_reviews.raw(file_id)

        reviews.append(review)
        sentiments.append(category)

df = pd.DataFrame({
    "review": reviews,
    "sentiment": sentiments
})

print("DATASET INFORMATION")
print("-------------------")
print("Total reviews:", len(df))
print("\nClass distribution:")
print(df["sentiment"].value_counts())

# --------------------------------------------------
# 2. Encode labels
# --------------------------------------------------

df["sentiment_encoded"] = df["sentiment"].map({
    "pos": 1,
    "neg": 0
})

X = df["review"]
y = df["sentiment_encoded"]

# --------------------------------------------------
# 3. Split the dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 4. Build a TF-IDF + Logistic Regression pipeline
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            max_features=20000
        )
    ),
    (
        "classifier",
        LogisticRegression(
        alpha=1.0,
        max_iter=1000,
        random_state=42
        )
    )
])

# --------------------------------------------------
# 5. Train the model
# --------------------------------------------------

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")

# --------------------------------------------------
# 6. Make predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

# --------------------------------------------------
# 7. Evaluate the model
# --------------------------------------------------

print("\nMODEL EVALUATION")
print("----------------")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print(
    "Precision:",
    round(precision_score(y_test, y_pred, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, y_pred, zero_division=0), 4)
)

print(
    "F1 Score:",
    round(f1_score(y_test, y_pred, zero_division=0), 4)
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

# --------------------------------------------------
# 8. Check training accuracy
# --------------------------------------------------

train_predictions = model.predict(X_train)

print(
    "\nTRAINING ACCURACY:",
    round(accuracy_score(y_train, train_predictions), 4)
)

# --------------------------------------------------
# 9. Test with new reviews
# --------------------------------------------------

new_reviews = [
    "This movie was absolutely amazing and wonderful",
    "The movie was boring, terrible and disappointing",
    "I really enjoyed this fantastic movie",
    "I hated this movie. It was a complete waste of time",
    "The acting was excellent and the story was brilliant"
]

new_predictions = model.predict(new_reviews)

print("\nNEW REVIEW PREDICTIONS")
print("----------------------")

for review, prediction in zip(new_reviews, new_predictions):

    sentiment = "Positive" if prediction == 1 else "Negative"

    print("\nReview:", review)
    print("Predicted sentiment:", sentiment)
