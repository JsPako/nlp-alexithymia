# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Required imports
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch import cuda
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import RobertaTokenizer

import dataset
import emotion_model
import sentiment_model
from logs import Logger


def get_predictions(model, data_loader, device):
    model = model.eval()  # Set model to evaluation mode

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Generating Predictions"):
            ids = batch['ids'].to(device, dtype=torch.long)
            mask = batch['mask'].to(device, dtype=torch.long)
            token_type_ids = batch['token_type_ids'].to(device, dtype=torch.long)
            targets = batch['targets'].to(device, dtype=torch.long)

            outputs = model(ids, mask, token_type_ids)
            # Get the predicted class index
            preds = torch.max(outputs.data, dim=1)[1]

            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())

    return np.array(all_targets), np.array(all_predictions)


random.seed(22544938)
sns.set_style('white')
sns.set_context("notebook", font_scale=1.35)
sns.set_palette('Spectral')

if __name__ == "__main__":
    log = Logger("production")
    device = 'cuda' if cuda.is_available() else 'cpu'
    log.info(f"Using device: {device}")

    sentiment, emotion = dataset.load()

    train_models = input("Train models (y/n): ")
    if train_models == "y":
        dataset.sentiment(log, True)
        dataset.emotion(log, True)

        if not os.path.exists("plots/"):
            log.warning("Plots directory does not exist, creating directory")
            os.makedirs("plots/")

        plt.figure(figsize=(8, 8))
        sns.histplot(data=sentiment, x='y')
        plt.xlabel("Labels")
        plt.ylabel("Frequency")
        plt.title("Distribution of sentiment dataset.")
        plt.tight_layout()
        plt.savefig("plots/sentiment_distribution.png")
        plt.show()

        plt.figure(figsize=(8, 8))
        sns.histplot(data=emotion, x='y')
        plt.xlabel("Labels")
        plt.xticks(rotation=90)
        plt.ylabel("Frequency")
        plt.yscale("log")
        plt.title("Distribution of emotion dataset.")
        plt.tight_layout()
        plt.savefig("plots/emotion_distribution.png")
        plt.show()

        Sentiment_Epoch = 5
        log.info("Starting the Roberta model training with sentiment dataset")
        sentiment_history = sentiment_model.start(sentiment, log, EPOCH=Sentiment_Epoch)

        plt.figure(figsize=(16, 16))
        plt.grid(True)
        sns.lineplot(y=sentiment_history["train_loss"], x=list(range(1, Sentiment_Epoch + 1)), label="Training Loss",
                     color=sns.color_palette("Spectral")[0])
        sns.lineplot(y=sentiment_history["train_accu"], x=list(range(1, Sentiment_Epoch + 1)),
                     label="Training Accuracy", color=sns.color_palette("Spectral")[1])
        sns.lineplot(y=sentiment_history["valid_loss"], x=list(range(1, Sentiment_Epoch + 1)), label="Validation Loss",
                     color=sns.color_palette("Spectral")[4])
        sns.lineplot(y=sentiment_history["valid_accu"], x=list(range(1, Sentiment_Epoch + 1)),
                     label="Validation Accuracy", color=sns.color_palette("Spectral")[5])
        plt.xticks(ticks=list(range(1, Sentiment_Epoch + 1)))
        plt.xlabel("Epochs")
        plt.ylabel("Value")
        plt.title("Sentiment Model training progress per Epoch.")
        plt.tight_layout()
        plt.legend(title="Metrics")
        plt.savefig("plots/sentiment_epoch_training")
        plt.show()

        plt.figure(figsize=(16, 16))
        plt.grid(True)
        sns.lineplot(y=sentiment_history["train_loss_steps"], x=list(range(len(sentiment_history["train_loss_steps"]))),
                     label="Training Loss", color=sns.color_palette("Spectral")[5])
        sns.lineplot(y=sentiment_history["train_accu_steps"], x=list(range(len(sentiment_history["train_loss_steps"]))),
                     label="Training Accuracy", color=sns.color_palette("Spectral")[0])
        plt.xticks(rotation=90, ticks=list(range(len(sentiment_history["train_loss_steps"]))))
        plt.xlabel("Every 2500th batch")
        plt.ylabel("Value")
        plt.title("Sentiment Model training progress per 2500 batches processed.")
        plt.tight_layout()
        plt.legend(title="Metrics")
        plt.savefig("plots/sentiment_step_training")
        plt.show()

        Emotion_Epoch = 5
        log.info("Starting the Roberta model training with Emotion dataset")
        emotion_history = emotion_model.start(emotion, log, EPOCH=Emotion_Epoch)

        plt.figure(figsize=(12, 12))
        plt.grid(True)
        sns.lineplot(y=emotion_history["train_loss"], x=list(range(1, Emotion_Epoch + 1)), label="Training Loss",
                     color=sns.color_palette("Spectral")[0])
        sns.lineplot(y=emotion_history["train_accu"], x=list(range(1, Emotion_Epoch + 1)), label="Training Accuracy",
                     color=sns.color_palette("Spectral")[1])
        sns.lineplot(y=emotion_history["valid_loss"], x=list(range(1, Emotion_Epoch + 1)), label="Validation Loss",
                     color=sns.color_palette("Spectral")[4])
        sns.lineplot(y=emotion_history["valid_accu"], x=list(range(1, Emotion_Epoch + 1)), label="Validation Accuracy",
                     color=sns.color_palette("Spectral")[5])
        plt.xticks(ticks=list(range(1, Emotion_Epoch + 1)))
        plt.xlabel("Epochs")
        plt.ylabel("Value")
        plt.title("Emotion Model training progress per Epoch.")
        plt.tight_layout()
        plt.legend(title="Metrics")
        plt.savefig("plots/emotion_epoch_training")
        plt.show()

        plt.figure(figsize=(12, 12))
        plt.grid(True)
        sns.lineplot(y=emotion_history["train_loss_steps"], x=list(range(len(emotion_history["train_loss_steps"]))),
                     label="Training Loss", color=sns.color_palette("Spectral")[5])
        sns.lineplot(y=emotion_history["train_accu_steps"], x=list(range(len(emotion_history["train_loss_steps"]))),
                     label="Training Accuracy", color=sns.color_palette("Spectral")[0])
        plt.xticks(rotation=90, ticks=list(range(len(emotion_history["train_loss_steps"]))))
        plt.xlabel("Every 2500th batch")
        plt.ylabel("Value")
        plt.title("Emotion Model training progress per 2500 batches processed.")
        plt.tight_layout()
        plt.legend(title="Metrics")
        plt.savefig("plots/emotion_step_training")
        plt.show()

    elif train_models == "n":
        log.info("Skipping training. Loading saved models for evaluation.")

        # --- Define Constants (should match training) ---
        # It's better if these are defined centrally or loaded from config
        # For now, assuming they match the values in the model .py files
        MAX_LEN = 256
        VALID_BATCH_SIZE = 384  # Use validation batch size for evaluation
        TRAIN_SPLIT_FRAC = 0.8
        RANDOM_STATE = 200  # IMPORTANT: Use the same random state as training

        # --- Define Model Paths ---
        # Adjust these paths if your final saved models have different names
        # (e.g., based on the last epoch number)
        SENTIMENT_MODEL_EPOCH = 5  # Assume we use the model from the last epoch trained above
        EMOTION_MODEL_EPOCH = 5  # Assume we use the model from the last epoch trained above
        sentiment_model_path = f"models/sentiment_epoch{SENTIMENT_MODEL_EPOCH}.bin"
        emotion_model_path = f"models/emotion_epoch{EMOTION_MODEL_EPOCH}.bin"

        # --- Check if model files exist ---
        if not os.path.exists(sentiment_model_path):
            log.error(f"Sentiment model file not found at: {sentiment_model_path}")
            exit()
        if not os.path.exists(emotion_model_path):
            log.error(f"Emotion model file not found at: {emotion_model_path}")
            exit()

        # --- Initialize Tokenizer ---
        log.info("Initializing RoBERTa tokenizer...")
        # Load from the saved vocab if training occurred, otherwise from base
        # For simplicity here, loading from base. If vocab was fine-tuned/saved, load from 'vocab/sentiment/' or 'vocab/emotion/'
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True)
        log.success("Tokenizer initialized.")

        # --- Load Saved Models ---
        log.info("Loading saved sentiment model...")
        # We need the class definition available (imported from sentiment_model.py)
        # Assuming sentiment_model.py has a class named SentimentRobertaClass
        log.info(f"Loading sentiment model from {sentiment_model_path} with weights_only=False")
        sentiment_loaded_model = torch.load(sentiment_model_path, map_location=torch.device(device), weights_only=False)
        # If it was saved as state_dict:
        # sentiment_loaded_model = sentiment_model.SentimentRobertaClass() # Instantiate
        # sentiment_loaded_model.load_state_dict(torch.load(sentiment_model_path, map_location=torch.device(device)))
        sentiment_loaded_model.to(device)
        sentiment_loaded_model.eval()  # Set to evaluation mode
        log.success("Sentiment model loaded.")

        log.info("Loading saved emotion model...")
        # We need the class definition available (imported from emotion_model.py)
        log.info(f"Loading emotion model from {emotion_model_path} with weights_only=False")
        emotion_loaded_model = torch.load(emotion_model_path, map_location=torch.device(device), weights_only=False)
        # If it was saved as state_dict:
        # emotion_loaded_model = emotion_model.RobertaClass() # Instantiate
        # emotion_loaded_model.load_state_dict(torch.load(emotion_model_path, map_location=torch.device(device)))
        emotion_loaded_model.to(device)
        emotion_loaded_model.eval()  # Set to evaluation mode
        log.success("Emotion model loaded.")

        # --- Split Datasets using the SAME logic as training ---
        log.info("Splitting datasets into train/test for evaluation...")
        # Sentiment Split
        sentiment_train_data = sentiment.sample(frac=TRAIN_SPLIT_FRAC, random_state=RANDOM_STATE)
        sentiment_test_data = sentiment.drop(sentiment_train_data.index).reset_index(drop=True)
        log.success(f"Sentiment Test Dataset size: {sentiment_test_data.shape}")

        # Emotion Split
        emotion_train_data = emotion.sample(frac=TRAIN_SPLIT_FRAC, random_state=RANDOM_STATE)
        emotion_test_data = emotion.drop(emotion_train_data.index).reset_index(drop=True)
        log.success(f"Emotion Test Dataset size: {emotion_test_data.shape}")

        # --- Prepare Test DataLoaders ---
        log.info("Preparing test dataloaders...")
        # Assume sentiment_model.py has a SentimentData class
        sentiment_test_set = sentiment_model.SentimentData(sentiment_test_data, tokenizer, MAX_LEN)
        emotion_test_set = emotion_model.EmotionData(emotion_test_data, tokenizer, MAX_LEN)

        test_params = {'batch_size': VALID_BATCH_SIZE,
                       'shuffle': False,  # No need to shuffle for evaluation
                       'num_workers': 4  # Adjust based on your system
                       }

        sentiment_test_loader = DataLoader(sentiment_test_set, **test_params)
        emotion_test_loader = DataLoader(emotion_test_set, **test_params)
        log.success("Test dataloaders ready.")

        # --- Generate Predictions ---
        log.info("Generating predictions for Sentiment model...")
        sentiment_targets, sentiment_preds = get_predictions(sentiment_loaded_model, sentiment_test_loader, device)
        log.success("Sentiment predictions generated.")

        log.info("Generating predictions for Emotion model...")
        emotion_targets, emotion_preds = get_predictions(emotion_loaded_model, emotion_test_loader, device)
        log.success("Emotion predictions generated.")

        # --- Create Plots Directory ---
        if not os.path.exists("plots/"):
            log.warning("Plots directory does not exist, creating directory")
            os.makedirs("plots/")

        # --- Generate and Plot Confusion Matrices ---
        log.info("Generating confusion matrices...")

        # Sentiment Confusion Matrix
        # Assuming binary classification: 0 = Negative, 1 = Positive (adjust if different)
        sentiment_labels = ['Negative', 'Positive']  # Make sure this matches your SentimentData mapping
        sentiment_cm = confusion_matrix(sentiment_targets, sentiment_preds)

        plt.figure(figsize=(8, 6))
        sns.heatmap(sentiment_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=sentiment_labels, yticklabels=sentiment_labels)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Sentiment Confusion Matrix (Test Set)')
        plt.tight_layout()
        plt.savefig("plots/sentiment_confusion_matrix.png")
        plt.show()
        log.success("Sentiment confusion matrix saved to plots/sentiment_confusion_matrix.png")

        # Emotion Confusion Matrix
        # Get labels from the EmotionData map, sorted by index
        emotion_map_inv = {v: k for k, v in emotion_model.EmotionData.map.items()}
        emotion_labels = [emotion_map_inv[i] for i in range(len(emotion_map_inv))]
        emotion_cm = confusion_matrix(emotion_targets, emotion_preds,
                                      labels=list(range(len(emotion_labels))))  # Ensure order

        plt.figure(figsize=(16, 14))
        sns.heatmap(emotion_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=emotion_labels, yticklabels=emotion_labels)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.title('Emotion Confusion Matrix (Test Set)')
        plt.tight_layout()
        plt.savefig("plots/emotion_confusion_matrix.png")
        plt.show()
        log.success("Emotion confusion matrix saved to plots/emotion_confusion_matrix.png")

        log.info("Evaluation finished.")

    else:
        log.warning("Invalid input. Please enter 'y' or 'n'.")
