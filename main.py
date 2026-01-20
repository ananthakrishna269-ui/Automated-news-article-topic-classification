
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv(r"data/news_dataset_1000_diverse.csv")

X = df["text"]       
y = df["category"]   


label_encoder = LabelEncoder()
y_numeric = label_encoder.fit_transform(y)

print("Label Encoding Mapping:")
for label, code in zip(label_encoder.classes_,
                       label_encoder.transform(label_encoder.classes_)):
    print(f"{label} -> {code}")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_numeric,
    test_size=0.2,
    random_state=42
)


vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nTF-IDF Feature Matrix Shape:")
print("Training data:", X_train_vec.shape)
print("Testing data :", X_test_vec.shape)


svm_model = LinearSVC()
svm_model.fit(X_train_vec, y_train)


y_pred = svm_model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))


print("\nEnter a news article for prediction:")
user_input = input()


user_vec = vectorizer.transform([user_input])


numeric_prediction = svm_model.predict(user_vec)[0]


final_prediction = label_encoder.inverse_transform(
    [numeric_prediction]
)[0]

print("\nPredicted News Category:", final_prediction)
