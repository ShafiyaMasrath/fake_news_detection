
import joblib


model = joblib.load('logistic_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
news = input("Enter a news article to check if it's Fake or True:\n")
news_tfidf = vectorizer.transform([news])
prediction = model.predict(news_tfidf)[0]
if prediction == 1:
    print("\n🚨 This news is likely FAKE!")
else:
    print("\n✅ This news is likely TRUE.")
