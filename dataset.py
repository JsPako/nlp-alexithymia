# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

import pandas as pd
import os.path

def sentiment(log, force_generate=False):
    if os.path.isfile("data/sentiment.csv") and force_generate == False:
        log.warning("Sentiment dataset is already saved on disk. To regenerate set the 'force_generate' flag to True")
        return
    log.info("Loading sentiment dataset that is split into 2 parts using pandas read csv method")
    sentiment_data_1 = pd.read_csv("original_data/Sentiment/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes_part_1.csv")
    sentiment_data_2 = pd.read_csv("original_data/Sentiment/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes_part_2.csv")
    
    log.success("Sentiment datasets are loaded, now starting the process of displaying each dataset part")
    print(sentiment_data_1)
    print(sentiment_data_2)
    
    log.info("Combining the 2 datasets parts into 1 dataset, and removing unnecessary 'review_title' column")
    sentiment = pd.concat([sentiment_data_1, sentiment_data_2], ignore_index=True)
    sentiment = sentiment.drop('review_title', axis=1)

    log.info("Datasets merged into a single dataframe. Now starting the conversion from [1,2,3,4,5] star review into [negative, neutral, positive]")
    sentiment.loc[sentiment["class_index"] == 3, "class_index"] = 'neutral'
    for column in [1,2]:
        mask = sentiment["class_index"] == column
        samples = sentiment[mask].sample(frac=0.5, random_state = 22544938).index
        sentiment.loc[samples, "class_index"] = 'negative'
    for column in [4,5]:
        mask = sentiment["class_index"] == column
        samples = sentiment[mask].sample(frac=0.5, random_state = 22544938).index
        sentiment.loc[samples, "class_index"] = 'positive'
    sentiment = sentiment.drop(sentiment[sentiment["class_index"].isin([1, 2, 4, 5])].index)
    sentiment = sentiment.reset_index(drop=True)
    
    log.success("Sentiment dataset prepared. 1, 2 star reviews were combined into negative. 4, 5 star reviews were combined into positive. Only 50% of each as to keep dataset balance")
    sentiment.rename(columns={"class_index" : "y", "review_text" : "x"}, inplace=True)
    print(sentiment)
    
    log.success("Displaying the distribution of the data to confirm")
    print(sentiment["y"].value_counts())

    if os.path.isfile("data/sentiment.csv"):
        log.info("Overwriting existing sentiment dataframe file")
        sentiment.to_csv("data/sentiment.csv", index=False, header=True)
    else:
        log.info("Saving sentiment dataframe to disk")
        sentiment.to_csv("data/sentiment.csv", index=False, header=True)

    if not os.path.isfile("data/sentiment.csv"):
        log.error("Sentiment dataframe NOT saved to disk")

def emotion(log, force_generate=False):
    if os.path.isfile("data/emotion.csv") and force_generate == False:
        log.warning("Emotion dataset is already saved on disk. To regenerate set the 'force_generate' flag to True")
        return
    log.info("Loading emotion dataset that is split into 5 parts using pandas read parquet method")
    emotion_data_1 = pd.read_parquet("original_data/Emotional/Emotions_Data_part_1.parquet")
    emotion_data_2 = pd.read_parquet("original_data/Emotional/Emotions_Data_part_2.parquet")
    emotion_data_3 = pd.read_parquet("original_data/Emotional/Emotions_Data_part_3.parquet")
    emotion_data_4 = pd.read_parquet("original_data/Emotional/emotion.parquet")
    emotion_data_5 = pd.read_parquet("original_data/Emotional/go_emotions.parquet")
    
    log.success("Emotion datasets are loaded, now starting the process of displaying each dataset part")
    print(emotion_data_1)
    print(emotion_data_2)
    print(emotion_data_3)
    print(emotion_data_4)
    print(emotion_data_5)

def load():
    sentiment = pd.read_csv("data/sentiment.csv")
    emotion = pd.read_csv("data/emotion.csv")
    return sentiment, emotion