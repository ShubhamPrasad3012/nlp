import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from preprocess import preprocess_data
from bert import get_embeddings
 
df = preprocess_data("../data/imdb_reviews.csv")

df = df.sample(2000)

if os.path.exists("../models/embeddings.npy"):
    print("Loading saved embeddings...")
    X_text = np.load("../models/embeddings.npy")
else:
    print("Generating embeddings (first time, slow)...")
    X_text = get_embeddings(df['review'].tolist())
     
    np.save("../models/embeddings.npy", X_text)
    print("Embeddings saved!")
  
ratings = df['rating'].values.reshape(-1, 1)
 
X = np.hstack((X_text, ratings))
y = df['bias'].values
 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
 
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)
 
y_pred = rf.predict(X_test)
print(classification_report(y_test, y_pred))
 
joblib.dump(rf, "../models/rf_model.pkl")
print("Model saved!")

print(df['bias'].value_counts())