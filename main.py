# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Required imports
import random
import dataset
import seaborn as sns
import matplotlib.pyplot as plt
from logs import Logger
import sentiment_model

random.seed(22544938)
sns.set_style('white')
sns.set_context("notebook", font_scale=1.35)
sns.set_palette('Spectral')

if __name__ == "__main__":
    log = Logger("production")
    dataset.sentiment(log)
    dataset.emotion(log)

    sentiment, emotion = dataset.load()
    
    plt.figure(figsize=(8, 8))
    sns.histplot(data=sentiment, x='y')
    plt.xlabel("Labels")
    plt.ylabel("Frequency")
    plt.title("Distribution of sentiment dataset.")
    plt.tight_layout()
    plt.savefig("plots/sentiment.png")
    plt.show()

    plt.figure(figsize=(8, 8))
    sns.histplot(data=emotion, x='y')
    plt.xlabel("Labels")
    plt.xticks(rotation=90)
    plt.ylabel("Frequency")
    plt.yscale("log")
    plt.title("Distribution of emotion dataset.")
    plt.tight_layout()
    plt.savefig("plots/emotion.png")
    plt.show()

    log.info("Starting the Roberta model training with sentiment analysis dataset")
    sentiment_model.start(sentiment, log)