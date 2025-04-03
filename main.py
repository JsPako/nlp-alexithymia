# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Required imports
import random

import torch
from torch import cuda
from transformers import RobertaTokenizer

import dataset
import emotion_model
import plots
import sentiment_model
from logs import Logger

Sentiment_Epoch = 6
Emotion_Epoch = 6

random.seed(22544938)
torch.manual_seed(22544938)

if cuda.is_available():
    torch.cuda.manual_seed_all(22544938)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    log = Logger("testing")
    device = 'cuda' if cuda.is_available() else 'cpu'
    log.info(f"Using device: {device}")

    log.success(f"Starting the model training, use server.py to use models instead")

    log.info("Preparing datasets...")
    dataset.sentiment(log, True)
    dataset.emotion(log, True)
    sentiment, emotion = dataset.load(log)
    log.success("Datasets loaded")

    plots.distribution(log, sentiment, "Sentiment")
    plots.distribution(log, emotion, "Emotion")

    log.info("Initialising RoBERTa tokenizer from roberta-base")
    try:
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True)
        log.success("Tokenizer initialized")

    except Exception as e:
        log.error(f"Failed to initialize tokenizer: {e}")
        exit()

    # ---------------------------------------
    # SENTIMENT MODEL TRAINING AND EVALUATION
    log.info(f"Starting the Sentiment model training for {Sentiment_Epoch} epochs")
    sentiment_history, sentiment_trained, sentiment_testing = sentiment_model.start(sentiment, log,
                                                                                    EPOCH=Sentiment_Epoch)
    log.success("Sentiment model training complete")

    log.info("Plotting training graphs for sentiment model")
    plots.training(log, sentiment_history, "Sentiment")
    plots.validation(log, sentiment_history, "Sentiment")
    log.success("Sentiment model graphs saved")

    log.info("Evaluating trained Sentiment model on the test set...")
    sentiment_trained.to(device)
    sentiment_trained.eval()
    sentiment_targets, sentiment_predictions = sentiment_model.get_predictions(sentiment_trained, sentiment_testing,
                                                                               device)
    log.success(f"Sentiment predictions generated for test set ({len(sentiment_targets)} samples)")

    log.info("Generating Sentiment evaluation plots and report...")
    plots.evaluation(log, sentiment_model, sentiment_targets, sentiment_predictions, "Sentiment")
    log.success("Sentiment evaluation complete")

    # SENTIMENT MODEL COMPLETE
    # ------------------------

    # -------------------------------------
    # EMOTION MODEL TRAINING AND EVALUATION
    log.info(f"Starting the Emotion model training for {Emotion_Epoch} epochs")
    emotion_history, emotion_trained, emotion_testing = emotion_model.start(emotion, log, EPOCH=Emotion_Epoch)
    log.success("Emotion model training complete")

    log.info("Plotting training grapgs for emotion model")
    plots.training(log, emotion_history, "Emotion")
    plots.validation(log, emotion_history, "Emotion")
    log.success("Emotion model graphs saved")

    log.info("Evaluating trained Emotion model on the test set...")
    emotion_trained.to(device)
    emotion_trained.eval()
    emotion_targets, emotion_predictions = emotion_model.get_predictions(emotion_trained, emotion_testing, device)
    log.success(f"Emotion predictions generated for test set ({len(emotion_targets)} samples)")

    log.info("Generating Emotion evaluation plots and report...")
    plots.evaluation(log, emotion_model, emotion_targets, emotion_predictions, "Emotion")
    log.success("Emotion evaluation complete")

    # EMOTION MODEL COMPLETE
    # ---------------------

    if device == 'cuda':
        torch.cuda.empty_cache()
        log.info("GPU cache cleared")

    log.success("Model training complete")
