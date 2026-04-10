import pandas as pd
import random

def detect_bias(review):
    strong_words = ["worst", "best", "amazing", "terrible", "awful", "perfect",
    "horrible", "brilliant", "masterpiece", "disaster", "garbage",
    "outstanding", "dreadful", "flawless", "pathetic", "phenomenal",
    "atrocious", "superb", "abysmal", "magnificent", "unwatchable",
    "breathtaking", "appalling", "sensational", "ridiculous", "epic"]
    for word in strong_words:
        if word in review.lower():
            return 1    
    return 0    

def assign_rating(sentiment):
    if sentiment == "positive":
        return random.randint(7, 10)
    else:
        return random.randint(1, 4)

def preprocess_data(path):
    df = pd.read_csv(path)
    
    df['bias'] = df['review'].apply(detect_bias)
    df['rating'] = df['sentiment'].apply(assign_rating)
    
    return df