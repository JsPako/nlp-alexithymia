# Python program made for the Synoptic Project
# Handles the loading, processing, saving, and splitting of sentiment and emotion datasets.
# Created by Jakub Swiniarski
# ID: 22544938

import os.path

import pandas as pd

RANDOM_STATE = 22544938
DATA_SPLIT_RANDOM_STATE = 200
TRAIN_SPLIT_FRACTION = 0.8

# Constants for File Paths
ORIGINAL_DATA_BASE_DIR = "original_data"
PROCESSED_DATA_DIR = "data"
SENTIMENT_OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, "sentiment.csv")
EMOTION_OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, "emotion.csv")


def sentiment(log, force_generate=False):
    # Check if file exists and if regeneration is forced
    if os.path.isfile(SENTIMENT_OUTPUT_FILE) and not force_generate:
        log.warning("Sentiment dataset is already saved on disk. To regenerate set the 'force_generate' flag to True")
        return

    log.info("Loading sentiment dataset that is split into 2 parts using pandas read csv method")
    try:
        sentiment_data_1 = pd.read_csv(
            os.path.join(ORIGINAL_DATA_BASE_DIR,
                         "Sentiment/amazon_reviews_part_1.csv"))
        sentiment_data_2 = pd.read_csv(
            os.path.join(ORIGINAL_DATA_BASE_DIR,
                         "Sentiment/amazon_reviews_part_2.csv"))
    except FileNotFoundError as e:
        log.error(
            f"Couldn't load original sentiment data file: {e}. Ensure 'original_data/Sentiment/' exists and contains the CSV files")
        return
    except Exception as e:
        log.error(f"Unexpected error occurred loading sentiment CSVs: {e}")
        return

    log.success("Sentiment datasets are loaded")
    log.info("Sentiment Part 1 Head:\n" + sentiment_data_1.head().to_string())
    log.info("Sentiment Part 2 Head:\n" + sentiment_data_2.head().to_string())

    log.info("Combining the 2 datasets parts into 1 dataframe, and removing unnecessary 'review_title' column")
    sentiment_df = pd.concat([sentiment_data_1, sentiment_data_2], ignore_index=True)
    sentiment_df = sentiment_df.drop('review_title', axis=1)

    log.info(
        "Datasets merged into a single dataframe. Converting from star review into [negative, partially negative, neutral, partially positive, positive]")

    # Mapping the star values into sentiment, keeping the original distribution.
    sentiment_df['class_index'] = sentiment_df['class_index'].astype(object)
    sentiment_df.loc[sentiment_df["class_index"] == 1, "class_index"] = 'negative'
    sentiment_df.loc[sentiment_df["class_index"] == 2, "class_index"] = 'partially negative'
    sentiment_df.loc[sentiment_df["class_index"] == 3, "class_index"] = 'neutral'
    sentiment_df.loc[sentiment_df["class_index"] == 4, "class_index"] = 'partially positive'
    sentiment_df.loc[sentiment_df["class_index"] == 5, "class_index"] = 'positive'

    # Keep only the rows that were successfully mapped.
    sentiment_final = sentiment_df[sentiment_df["class_index"].isin(['negative',
                                                                     'partially negative',
                                                                     'neutral',
                                                                     'partially positive',
                                                                     'positive'])].copy()
    sentiment_final = sentiment_final.reset_index(drop=True)

    # Rename the columns to x, and y
    # and use the new mapped negative neutral and positive rows
    log.success("Sentiment dataset prepared")
    sentiment_final.rename(columns={"review_text": "x", "class_index": "y"}, inplace=True)

    log.success("Final Sentiment DataFrame structure")
    log.info("Sentiment Final Head:\n" + sentiment_final.head().to_string())

    log.success("Displaying the distribution of the final data to confirm")
    log.success(sentiment_final["y"].value_counts())

    # Ensure data directory exists before saving
    if not os.path.exists(PROCESSED_DATA_DIR):
        log.warning(f"Directory '{PROCESSED_DATA_DIR}' does not exist, creating directory")
        try:
            os.makedirs(PROCESSED_DATA_DIR)
        except OSError as e:
            log.error(f"Failed to create directory '{PROCESSED_DATA_DIR}': {e}")
            return

    # Save to CSV
    if os.path.isfile(SENTIMENT_OUTPUT_FILE):
        log.warning(f"Overwriting existing sentiment dataframe file: {SENTIMENT_OUTPUT_FILE}")
    else:
        log.success(f"Saving sentiment dataframe to disk: {SENTIMENT_OUTPUT_FILE}")

    try:
        sentiment_final.to_csv(SENTIMENT_OUTPUT_FILE, index=False, header=True)

        # Check if sentiment actually was saved
        if not os.path.isfile(SENTIMENT_OUTPUT_FILE):
            log.error("Sentiment dataframe was NOT saved to disk (unexpected error after saving attempt)")
        else:
            log.success("Sentiment dataframe successfully saved")
    except Exception as e:
        log.error(f"Failed to save sentiment dataframe to disk: {e}")


def emotion(log, force_generate=False):
    # Check if file exists and if regeneration is forced
    if os.path.isfile(EMOTION_OUTPUT_FILE) and not force_generate:
        log.warning("Emotion dataset is already saved on disk. To regenerate set the 'force_generate' flag to True")
        return

    log.info("Loading emotion dataset parts using pandas read parquet method")
    try:
        # Load the 1st dataset and combine
        emotion_data_1 = pd.read_parquet(os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/Emotions_Data_part_1.parquet"))
        emotion_data_2 = pd.read_parquet(os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/Emotions_Data_part_2.parquet"))
        emotion_data_3 = pd.read_parquet(os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/Emotions_Data_part_3.parquet"))
        emotion_combined_123 = pd.concat([emotion_data_1, emotion_data_2, emotion_data_3], ignore_index=True)

        # Final 1st dataset
        emotion_combined_123 = emotion_combined_123.drop('label', axis=1)

        # Load the 2nd dataset, and change labels from number to text
        emotion_data_4 = pd.read_parquet(os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/emotion.parquet"))

        log.info("Mapping numeric labels in dataset part 4 to text labels")
        emotion_data_4['label'] = emotion_data_4['label'].astype(object)
        emotion_data_4.loc[emotion_data_4["label"] == 0, "label"] = 'sadness'
        emotion_data_4.loc[emotion_data_4["label"] == 1, "label"] = 'joy'
        emotion_data_4.loc[emotion_data_4["label"] == 2, "label"] = 'love'
        emotion_data_4.loc[emotion_data_4["label"] == 3, "label"] = 'anger'
        emotion_data_4.loc[emotion_data_4["label"] == 4, "label"] = 'fear'
        emotion_data_4.loc[emotion_data_4["label"] == 5, "label"] = 'surprise'

        # Final 2nd dataset
        emotion_data_4.rename(columns={'label': 'label_text'}, inplace=True)

        # Load the 3rd and final google dataset
        emotion_data_5 = pd.read_parquet(
            os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/google_emotions_part_1.parquet"))
        emotion_data_6 = pd.read_parquet(
            os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/google_emotions_part_2.parquet"))
        emotion_data_7 = pd.read_parquet(
            os.path.join(ORIGINAL_DATA_BASE_DIR, "Emotional/google_emotions_part_3.parquet"))

        log.info("Processing Google emotion dataset parts (extracting first label, mapping ID to text)")
        emotion_data_google = pd.concat([emotion_data_5, emotion_data_6, emotion_data_7], ignore_index=True)
        emotion_data_google['labels'] = [str(arr[0]) for arr in emotion_data_google['labels']]
        emotion_data_google = emotion_data_google.drop('id', axis=1)

        google_labels = ["admiration", "amusement", "anger", "annoyance", "approval", "caring",
                         "confusion", "curiosity", "desire", "disappointment", "disapproval",
                         "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
                         "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
                         "remorse", "sadness", "surprise", "neutral"]
        for label in range(0, 28):
            emotion_data_google.loc[emotion_data_google["labels"] == str(label), "labels"] = google_labels[label]

        log.info("Combing all 7 dataset parts into 1 big dataframe")
        emotion_data_google.rename(columns={'labels': 'label_text'}, inplace=True)

        log.success("Emotion dataset parts loaded and pre-processed")
        log.info("Emotion Part 1-3 Head:\n" + emotion_combined_123.head().to_string())
        log.info("Emotion Part 4 Head:\n" + emotion_data_4.head().to_string())
        log.info("Emotion Google Parts Head:\n" + emotion_data_google.head().to_string())

        log.info("Combining all dataset parts into 1 big dataframe")
        emotion_final = pd.concat([
            emotion_combined_123,
            emotion_data_4,
            emotion_data_google
        ], ignore_index=True)

        log.info("Consolidate into emotion groupings")
        joy_mapping = ["joy", "admiration", "amusement", "approval", "excitement", "gratitude", "optimism", "pride",
                       "relief"]
        for label in joy_mapping:
            emotion_final.loc[emotion_final["label_text"] == label, "label_text"] = "joy"

        anger_mapping = ["anger", "annoyance", "disapproval", "disgust"]
        for label in anger_mapping:
            emotion_final.loc[emotion_final["label_text"] == label, "label_text"] = "anger"

        sadness_mapping = ["sadness", "disappointment", "grief", "remorse", "embarrassment"]
        for label in sadness_mapping:
            emotion_final.loc[emotion_final["label_text"] == label, "label_text"] = "sadness"

        emotion_final.loc[emotion_final["label_text"] == "nervousness", "label_text"] = "fear"
        emotion_final.loc[emotion_final["label_text"] == "realization", "label_text"] = "surprise"
        emotion_final.loc[emotion_final["label_text"] == "desire", "label_text"] = "love"
        emotion_final.loc[emotion_final["label_text"] == "caring", "label_text"] = "love"
        emotion_final.loc[emotion_final["label_text"] == "curiosity", "label_text"] = "neutral"
        emotion_final.loc[emotion_final["label_text"] == "confusion", "label_text"] = "neutral"

        # Drop rows where mapping might have failed or text is missing
        rows_before_drop = len(emotion_final)
        emotion_final.dropna(subset=['text', 'label_text'], inplace=True)
        rows_after_drop = len(emotion_final)
        if rows_before_drop > rows_after_drop:
            log.warning(
                f"Dropped {rows_before_drop - rows_after_drop} rows with missing text or labels during final combination")

        log.success("Emotion dataset fully prepared")

        # Rename columns to x, and y
        emotion_final.rename(columns={"text": "x", "label_text": "y"}, inplace=True)
        log.success("Final Emotion DataFrame structure:")
        log.info("Emotion Final Head:\n" + emotion_final.head().to_string())

        log.success("Displaying the distribution of each class")
        log.success(emotion_final["y"].value_counts())

    except FileNotFoundError as e:
        log.error(
            f"Could not load original emotion data file: {e}. Please ensure 'original_data/Emotional/' exists and contains the parquet files")
        return
    except Exception as e:
        log.error(f"An unexpected error occurred during emotion data processing: {e}")
        return

    # Ensure data directory exists before saving
    if not os.path.exists(PROCESSED_DATA_DIR):
        log.warning(f"Directory '{PROCESSED_DATA_DIR}' does not exist, creating directory")
        try:
            os.makedirs(PROCESSED_DATA_DIR)
        except OSError as e:
            log.error(f"Failed to create directory '{PROCESSED_DATA_DIR}': {e}")
            return

    # Save to CSV
    if os.path.isfile(EMOTION_OUTPUT_FILE):
        log.warning(f"Overwriting existing emotion dataframe file: {EMOTION_OUTPUT_FILE}")
    else:
        log.success(f"Saving emotion dataframe to disk: {EMOTION_OUTPUT_FILE}")

    try:
        emotion_final.to_csv(EMOTION_OUTPUT_FILE, index=False, header=True)

        # Check if emotion actually was saved
        if not os.path.isfile(EMOTION_OUTPUT_FILE):
            log.error("Emotion dataframe was NOT saved to disk (unexpected error after saving attempt)")
        else:
            log.success("Emotion dataframe successfully saved")
    except Exception as e:
        log.error(f"Failed to save emotion dataframe to disk: {e}")


def load(log=None):
    sentiment_df = None
    emotion_df = None

    # Try to load the dataset from storage, and return any success, or error messages.
    try:
        if log: log.info(f"Attempting to load {SENTIMENT_OUTPUT_FILE}")
        sentiment_df = pd.read_csv(SENTIMENT_OUTPUT_FILE)
        if log: log.success("Sentiment data loaded")
    except FileNotFoundError:
        if log: log.error(f"File not found: {SENTIMENT_OUTPUT_FILE}. Run the generation script first")
        pass
    except Exception as e:
        if log: log.error(f"Error loading {SENTIMENT_OUTPUT_FILE}: {e}")
        pass

    # Attempt the same loading method for the emotion dataset
    try:
        if log: log.info(f"Attempting to load {EMOTION_OUTPUT_FILE}")
        emotion_df = pd.read_csv(EMOTION_OUTPUT_FILE)
        if log: log.success("Emotion data loaded")
    except FileNotFoundError:
        if log: log.error(f"File not found: {EMOTION_OUTPUT_FILE}. Run the generation script first")
        pass
    except Exception as e:
        if log: log.error(f"Error loading {EMOTION_OUTPUT_FILE}: {e}")
        pass

    # Check for empty dataframes to ensure they were loaded successfully
    if sentiment_df is not None and sentiment_df.empty:
        if log: log.warning(f"Loaded sentiment dataframe '{SENTIMENT_OUTPUT_FILE}' is empty")
    if emotion_df is not None and emotion_df.empty:
        if log: log.warning(f"Loaded emotion dataframe '{EMOTION_OUTPUT_FILE}' is empty")

    return sentiment_df, emotion_df


def test(sentiment_full_df, emotion_full_df, log):
    # Validate that there is data
    if sentiment_full_df is None or sentiment_full_df.empty:
        log.error("Can't split - Input sentiment DataFrame is empty or None")
        return None, None
    if emotion_full_df is None or emotion_full_df.empty:
        log.error("Can't split - Input emotion DataFrame is empty or None")
        return None, None

    log.info(
        f"Splitting datasets using train_frac={TRAIN_SPLIT_FRACTION} \
        and random_state={DATA_SPLIT_RANDOM_STATE} to get test datasets")

    # Sentiment Split
    sentiment_train_data = sentiment_full_df.sample(frac=TRAIN_SPLIT_FRACTION, random_state=DATA_SPLIT_RANDOM_STATE)
    sentiment_test_data = sentiment_full_df.drop(sentiment_train_data.index).reset_index(drop=True)
    log.success(f"Sentiment Test Dataset extracted. Size: {sentiment_test_data.shape}")
    if sentiment_test_data.empty:
        log.warning("Sentiment test dataset is empty")

    # Emotion Split
    emotion_train_data = emotion_full_df.sample(frac=TRAIN_SPLIT_FRACTION, random_state=DATA_SPLIT_RANDOM_STATE)
    emotion_test_data = emotion_full_df.drop(emotion_train_data.index).reset_index(drop=True)
    log.success(f"Emotion Test Dataset extracted. Size: {emotion_test_data.shape}")
    if emotion_test_data.empty:
        log.warning("Emotion test dataset is empty")

    return sentiment_test_data, emotion_test_data
