import os
import numpy as np
import joblib
from src.bert import get_embeddings

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "rf_model.pkl")

rf = joblib.load(model_path)

def predict_review(text, rating):
    emb = get_embeddings([text])
    rating = np.array([[rating]])
    
    X = np.hstack((emb, rating))
    pred = rf.predict(X)[0]
    
    return "Biased" if pred == 1 else "Unbiased"
 
print(predict_review("This movie is absolutely amazing!", 9))