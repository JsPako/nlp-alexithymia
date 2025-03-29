# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

import os.path

import pandas as pd


def sentiment(log, force_generate=False):
    if os.path.isfile("data/sentiment.csv") and force_generate == False:
        log.warning("Sentiment dataset is already saved on disk. To regenerate set the 'force_generate' flag to True")
        return
    log.info("Loading sentiment dataset that is split into 2 parts using pandas read csv method")
    sentiment_data_1 = pd.read_csv(
        "original_data/Sentiment/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes_part_1.csv")
    sentiment_data_2 = pd.read_csv(
        "original_data/Sentiment/Amazon_Reviews_for_Sentiment_Analysis_fine_grained_5_classes_part_2.csv")

    log.success("Sentiment datasets are loaded, now starting the process of displaying each dataset part")
    log.success(sentiment_data_1)
    log.success(sentiment_data_2)

    log.info("Combining the 2 datasets parts into 1 dataset, and removing unnecessary 'review_title' column")
    sentiment = pd.concat([sentiment_data_1, sentiment_data_2], ignore_index=True)
    sentiment = sentiment.drop('review_title', axis=1)

    log.info(
        "Datasets merged into a single dataframe. Now starting the conversion from [1,2,3,4,5] star review into [negative, neutral, positive]")
    sentiment.loc[sentiment["class_index"] == 3, "class_index"] = 'neutral'
    for column in [1, 2]:
        mask = sentiment["class_index"] == column
        samples = sentiment[mask].sample(frac=0.5, random_state=22544938).index
        sentiment.loc[samples, "class_index"] = 'negative'
    for column in [4, 5]:
        mask = sentiment["class_index"] == column
        samples = sentiment[mask].sample(frac=0.5, random_state=22544938).index
        sentiment.loc[samples, "class_index"] = 'positive'
    sentiment = sentiment.drop(sentiment[sentiment["class_index"].isin([1, 2, 4, 5])].index)
    sentiment = sentiment.reset_index(drop=True)

    log.success(
        "Sentiment dataset prepared. 1, 2 star reviews were combined into negative. 4, 5 star reviews were combined into positive. Only 50% of each as to keep dataset balance")
    sentiment.rename(columns={"class_index": "y", "review_text": "x"}, inplace=True)
    sentiment = sentiment[sentiment.columns[::-1]]
    log.success(sentiment)

    log.success("Displaying the distribution of the data to confirm")
    log.success(sentiment["y"].value_counts())

    if os.path.isfile("data/sentiment.csv"):
        log.warning("Overwriting existing sentiment dataframe file")
        sentiment.to_csv("data/sentiment.csv", index=False, header=True)
    else:
        log.success("Saving sentiment dataframe to disk")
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
    emotion_data_5 = pd.read_parquet("original_data/Emotional/google_emotions_part_1.parquet")
    emotion_data_6 = pd.read_parquet("original_data/Emotional/google_emotions_part_2.parquet")
    emotion_data_7 = pd.read_parquet("original_data/Emotional/google_emotions_part_3.parquet")

    log.success("Emotion datasets are loaded, now starting the process of displaying each dataset part")
    log.success(emotion_data_1)
    log.success(emotion_data_4)
    log.success(emotion_data_5)

    log.info("Combining the 3 datasets parts into 1 dataset, and removing unnecessary 'label' column")
    emotion = pd.concat([emotion_data_1, emotion_data_2, emotion_data_3], ignore_index=True)
    emotion = emotion.drop('label', axis=1)

    log.info("Changing the column name from 'label' to 'label_text, and changing label index to label value")
    emotion_data_4.loc[emotion_data_4["label"] == 0, "label"] = 'sadness'
    emotion_data_4.loc[emotion_data_4["label"] == 1, "label"] = 'joy'
    emotion_data_4.loc[emotion_data_4["label"] == 2, "label"] = 'love'
    emotion_data_4.loc[emotion_data_4["label"] == 3, "label"] = 'anger'
    emotion_data_4.loc[emotion_data_4["label"] == 4, "label"] = 'fear'
    emotion_data_4.loc[emotion_data_4["label"] == 5, "label"] = 'surprise'
    emotion_data_4.rename(columns={'label': 'label_text'}, inplace=True)

    log.info("Now combining part 4 out of 7 into a single dataframe")
    emotion = pd.concat([emotion, emotion_data_4], ignore_index=True)

    log.info("Re-formatting the final 3 google dataset parts into 1")
    emotion_data_google = pd.concat([emotion_data_5, emotion_data_6, emotion_data_7], ignore_index=True)
    emotion_data_google['labels'] = [str(arr[0]) for arr in emotion_data_google['labels']]
    emotion_data_google = emotion_data_google.drop('id', axis=1)

    log.info(
        "Converting label ids in the google dataset to strings, (SARCASM is not included in this dataset), while it is in the other ones")
    google_labels = ["admiration", "amusement", "anger", "annoyance", "approval", "caring",
                     "confusion", "curiosity", "desire", "disappointment", "disapproval",
                     "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
                     "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
                     "remorse", "sadness", "surprise", "neutral"]
    for label in range(0, 28):
        emotion_data_google.loc[emotion_data_google["labels"] == str(label), "labels"] = google_labels[label]

    log.info("Combing all 7 dataset parts into 1 big dataframe")
    emotion_data_google.rename(columns={'labels': 'label_text'}, inplace=True)
    emotion = pd.concat([emotion, emotion_data_google], ignore_index=True)

    log.success("Emotion dataset fully prepared")
    emotion.rename(columns={"label_text": "y", "text": "x"}, inplace=True)
    log.success(emotion)

    log.success("Displaying the distribution of each class, which is not equal unlike the sentiment dataset")
    log.success(emotion["y"].value_counts())

    if not os.path.exists("data/"):
        log.warning("Data directory does not exist, creating directory")
        os.makedirs("data/")

    if os.path.isfile("data/emotion.csv"):
        log.warning("Overwriting existing emotion dataframe file")
        emotion.to_csv("data/emotion.csv", index=False, header=True)
    else:
        log.success("Saving emotion dataframe to disk")
        emotion.to_csv("data/emotion.csv", index=False, header=True)

    if not os.path.isfile("data/emotion.csv"):
        log.error("Emotion dataframe NOT saved to disk")


def load():
    sentiment = pd.read_csv("data/sentiment.csv")
    emotion = pd.read_csv("data/emotion.csv")
    return sentiment, emotion
