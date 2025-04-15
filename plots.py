# Python program made for the Synoptic Project
# Handles visual representation of the datasets, model training, and evaluation.
# Created by Jakub Swiniarski
# ID: 22544938

import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def distribution(log, data, name):
    if not os.path.exists("plots/"):
        log.warning("Plots directory does not exist, creating directory")
        os.makedirs("plots/")

    sns.set_style('ticks')
    sns.set_style('white')
    sns.set_theme(font_scale=1.35)
    sns.set_context("notebook")
    sns.set_palette('Set1')
    plt.figure(figsize=(8, 8))
    sns.histplot(data=data, x='y')
    plt.xlabel("Labels")
    plt.xticks(rotation=45)
    plt.ylabel("Frequency")
    plt.title(f"Distribution of {name} dataset.")
    plt.tight_layout()
    plt.savefig(f"plots/{name}_distribution.png", dpi=300, bbox_inches="tight")
    plt.show()
    log.success(f"Distribution of {name} dataset saved in plots/{name}_distribution.png")


def training(log, data, name):
    if not os.path.exists("plots/"):
        log.warning("Plots directory does not exist, creating directory")
        os.makedirs("plots/")

    sns.set_style('ticks')
    sns.set_style('white')
    sns.set_theme(font_scale=1.35)
    sns.set_context("notebook")
    sns.set_palette('Set1')

    clean_data = []
    for index in range(11, len(data["loss"]), 11):
        clean_data.append(index)
    for item in sorted(clean_data, reverse=True):
        del data["loss"][item]
        del data["accuracy"][item]

    plt.figure(figsize=(24, 7))
    plt.grid(True)
    sns.lineplot(y=data['loss'], x=list(range(len(data["loss"]))),
                 label="Training Loss", color=sns.color_palette("Set1")[1],
                 linewidth=2)
    sns.lineplot(y=data["accuracy"], x=list(range(len(data["accuracy"]))),
                 label="Training Accuracy", color=sns.color_palette("Set1")[0],
                 linewidth=2)
    ticks = list(range(len(data["loss"])))
    formatted_ticks = [f"{tick * 10}%" for tick in ticks]
    plt.xticks(rotation=45, ticks=ticks, labels=formatted_ticks)
    plt.xlabel("Amount of dataset seen by the model.")
    plt.ylabel("Value")
    plt.title(f"{name} Model training progress per 10% of seen dataset.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig(f"plots/{name}_training", dpi=300, bbox_inches="tight")
    plt.show()
    log.success(f"Training progress of {name} model saved in plots/{name}_training.png")


def validation(log, data, name):
    if not os.path.exists("plots/"):
        log.warning("Plots directory does not exist, creating directory")
        os.makedirs("plots/")

    sns.set_style('ticks')
    sns.set_style('white')
    sns.set_theme(font_scale=1.35)
    sns.set_context("notebook")
    sns.set_palette('Set1')

    clean_data = []
    for index in range(11, len(data["loss"]), 11):
        clean_data.append(index)
    for item in sorted(clean_data, reverse=True):
        del data["loss"][item]
        del data["accuracy"][item]

    plt.figure(figsize=(24, 7))
    plt.grid(True)
    sns.lineplot(y=data['valid_loss'], x=list(range(len(data["valid_loss"]))),
                 label="Validation Loss", color=sns.color_palette("Set1")[0],
                 linewidth=2)
    sns.lineplot(y=data["valid_accuracy"], x=list(range(len(data["valid_accuracy"]))),
                 label="Validation Accuracy", color=sns.color_palette("Set1")[1],
                 linewidth=2)

    ticks = list(range(len(data["valid_loss"])))
    formatted_ticks = [f"{tick * 10}%" for tick in ticks]
    plt.xticks(rotation=45, ticks=ticks, labels=formatted_ticks)
    plt.xlabel("Amount of dataset seen by the model.")
    plt.ylabel("Value")
    plt.title(f"{name} Model validation progress per 10% of seen dataset.")
    plt.tight_layout()
    plt.legend(title="Metrics")
    plt.savefig(f"plots/{name}_validation", dpi=300, bbox_inches="tight")
    plt.show()
    log.success(f"Validation progress of {name} model saved in plots/{name}_validation.png")


def evaluation(log, model, targets, predictions, name):
    if name == "Emotion":
        if not hasattr(model.EmotionData, 'map'):
            log.error("Data class must have a 'map' attribute (dict) defining {label: index}")
            return

        emotion_map_inv = {v: k for k, v in model.EmotionData.map.items()}
        labels = [emotion_map_inv[i] for i in sorted(emotion_map_inv.keys())]
        label_indices = list(range(len(labels)))

    if name == "Sentiment":
        if not hasattr(model.SentimentData, 'map'):
            log.error("Data class must have a 'map' attribute (dict) defining {label: index}")
            return

        sentiment_map = {v: k for k, v in model.SentimentData.map.items()}
        labels = [sentiment_map[i] for i in sorted(sentiment_map.keys())]
        label_indices = list(range(len(labels)))

    if not os.path.exists("plots/"):
        log.warning("Plots directory does not exist, creating directory")
        os.makedirs("plots/")

    sns.set_style('ticks')
    sns.set_style('white')
    sns.set_theme(font_scale=1.35)
    sns.set_context("notebook")
    sns.set_palette('Set1')
    cm_norm = confusion_matrix(targets, predictions, labels=label_indices, normalize='true')

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap="Reds",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45)
    plt.title(f'{name} Confusion Matrix')
    plt.tight_layout(pad=2)
    plt.savefig(f"plots/{name}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()
    log.success(f"Confusion Matrix of {name} model saved in plots/{name}_confusion_matrix.png")

    file = open(f"plots/{name}_report.txt", "w")
    file.write(classification_report(targets, predictions, labels=label_indices,
                                     target_names=labels, digits=4, zero_division=0))
    file.close()
