# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Required imports
import os
import random
import dataset
import sentiment_model
import emotion_model
import seaborn as sns
import matplotlib.pyplot as plt
from logs import Logger

random.seed(22544938)
sns.set_style('white')
sns.set_context("notebook", font_scale=1.35)
sns.set_palette('Spectral')

if __name__ == "__main__":
    log = Logger("production")
    dataset.sentiment(log, True)
    dataset.emotion(log, True)

    sentiment, emotion = dataset.load()
    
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

    """ Sentiment_Epoch = 5
    log.info("Starting the Roberta model training with sentiment dataset")
    sentiment_history = sentiment_model.start(sentiment, log, EPOCH = Sentiment_Epoch)

    plt.figure(figsize=(16,16))
    plt.grid(True)
    sns.lineplot(y=sentiment_history["train_loss"], x=list(range(1,Sentiment_Epoch+1)), label="Training Loss", color=sns.color_palette("Spectral")[0])
    sns.lineplot(y=sentiment_history["train_accu"], x=list(range(1,Sentiment_Epoch+1)), label="Training Accuracy", color=sns.color_palette("Spectral")[1])
    sns.lineplot(y=sentiment_history["valid_loss"], x=list(range(1,Sentiment_Epoch+1)), label="Validation Loss", color=sns.color_palette("Spectral")[4])
    sns.lineplot(y=sentiment_history["valid_accu"], x=list(range(1,Sentiment_Epoch+1)), label="Validation Accuracy", color=sns.color_palette("Spectral")[5])
    plt.xticks(ticks=list(range(1,Sentiment_Epoch+1)))
    plt.xlabel("Epochs")
    plt.ylabel("Value")
    plt.title("Sentiment Model training progress per Epoch.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig("plots/sentiment_epoch_training")
    plt.show()

    plt.figure(figsize=(16,16))
    plt.grid(True)
    sns.lineplot(y=sentiment_history["train_loss_steps"], x=list(range(len(sentiment_history["train_loss_steps"]))), label="Training Loss", color=sns.color_palette("Spectral")[5])
    sns.lineplot(y=sentiment_history["train_accu_steps"], x=list(range(len(sentiment_history["train_loss_steps"]))), label="Training Accuracy", color=sns.color_palette("Spectral")[0])
    plt.xticks(rotation=90, ticks=list(range(len(sentiment_history["train_loss_steps"]))))
    plt.xlabel("Every 2500th batch")
    plt.ylabel("Value")
    plt.title("Sentiment Model training progress per 2500 batches processed.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig("plots/sentiment_step_training")
    plt.show() """

    Emotion_Epoch = 5
    log.info("Starting the Roberta model training with Emotion dataset")
    emotion_history = emotion_model.start(emotion, log, EPOCH = Emotion_Epoch)

    plt.figure(figsize=(12,12))
    plt.grid(True)
    sns.lineplot(y=emotion_history["train_loss"], x=list(range(1,Emotion_Epoch+1)), label="Training Loss", color=sns.color_palette("Spectral")[0])
    sns.lineplot(y=emotion_history["train_accu"], x=list(range(1,Emotion_Epoch+1)), label="Training Accuracy", color=sns.color_palette("Spectral")[1])
    sns.lineplot(y=emotion_history["valid_loss"], x=list(range(1,Emotion_Epoch+1)), label="Validation Loss", color=sns.color_palette("Spectral")[4])
    sns.lineplot(y=emotion_history["valid_accu"], x=list(range(1,Emotion_Epoch+1)), label="Validation Accuracy", color=sns.color_palette("Spectral")[5])
    plt.xticks(ticks=list(range(1,Emotion_Epoch+1)))
    plt.xlabel("Epochs")
    plt.ylabel("Value")
    plt.title("Emotion Model training progress per Epoch.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig("plots/emotion_epoch_training")
    plt.show()

    plt.figure(figsize=(12,12))
    plt.grid(True)
    sns.lineplot(y=emotion_history["train_loss_steps"], x=list(range(len(emotion_history["train_loss_steps"]))), label="Training Loss", color=sns.color_palette("Spectral")[5])
    sns.lineplot(y=emotion_history["train_accu_steps"], x=list(range(len(emotion_history["train_loss_steps"]))), label="Training Accuracy", color=sns.color_palette("Spectral")[0])
    plt.xticks(rotation = 90, ticks=list(range(len(emotion_history["train_loss_steps"]))))
    plt.xlabel("Every 2500th batch")
    plt.ylabel("Value")
    plt.title("Emotion Model training progress per 2500 batches processed.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig("plots/emotion_step_training")
    plt.show()