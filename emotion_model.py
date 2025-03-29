# Python program modified for the Synoptic Project
# Modified by Jakub Swiniarski 
# ID: 22544938
# Original : https://colab.research.google.com/github/DhavalTaunk08/NLP_scripts/blob/master/sentiment_analysis_using_roberta.ipynb#scrollTo=XYZ7YuJ5InOS

import os

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import cuda
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer


class EmotionData(Dataset):
    map = {'sarcasm': 0, 'fear': 1, 'desire': 2, 'curiosity': 3, 'disappointment': 4,
           'surprise': 5, 'grief': 6, 'realization': 7, 'caring': 8, 'gratitude': 9,
           'excitement': 10, 'optimism': 11, 'relief': 12, 'annoyance': 13, 'embarrassment': 14,
           'nervousness': 15, 'pride': 16, 'remorse': 17, 'disgust': 18, 'neutral': 19,
           'joy': 20, 'sadness': 21, 'approval': 22, 'anger': 23, 'disapproval': 24,
           'love': 25, 'amusement': 26, 'admiration': 27, 'confusion': 28}

    def label_to_id(self, label):
        return self.map.get(label, -1)

    def __init__(self, dataframe, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.data = dataframe
        self.text = dataframe.x
        self.targets = self.data.y
        self.max_len = max_len

    def __len__(self):
        return len(self.text)

    def __getitem__(self, index):
        text = str(self.text[index])
        text = " ".join(text.split())

        inputs = self.tokenizer.encode_plus(
            text,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True
        )
        ids = inputs['input_ids']
        mask = inputs['attention_mask']
        token_type_ids = inputs["token_type_ids"]

        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'token_type_ids': torch.tensor(token_type_ids, dtype=torch.long),
            'targets': torch.tensor(self.label_to_id(self.targets[index]), dtype=torch.long)
        }


class RobertaClass(torch.nn.Module):
    def __init__(self):
        super(RobertaClass, self).__init__()
        self.l1 = RobertaModel.from_pretrained("roberta-base")
        self.pre_classifier = torch.nn.Linear(768, 768)
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, 29)

    def forward(self, input_ids, attention_mask, token_type_ids):
        output_1 = self.l1(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        hidden_state = output_1[0]
        pooler = hidden_state[:, 0]
        pooler = self.pre_classifier(pooler)
        pooler = torch.nn.ReLU()(pooler)
        pooler = self.dropout(pooler)
        output = self.classifier(pooler)
        return output


# Defining the training function on the 80% of the dataset for tuning the distilbert model
def train(model, training_loader, epoch, scaler, loss_function, optimizer, device, log, history):
    tr_loss = 0
    n_correct = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    model.train()

    for _, data in tqdm(enumerate(training_loader, 0)):
        ids = data['ids'].to(device, dtype=torch.long)
        mask = data['mask'].to(device, dtype=torch.long)
        token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
        targets = data['targets'].to(device, dtype=torch.long)

        optimizer.zero_grad()
        with autocast(device_type=device):
            outputs = model(ids, mask, token_type_ids)
            loss = loss_function(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        tr_loss += loss.item()
        big_idx = torch.max(outputs.data, dim=1)[1]
        n_correct += calculate_accuracy(big_idx, targets)

        nb_tr_steps += 1
        nb_tr_examples += targets.size(0)

        if _ % 2500 == 0:
            loss_step = tr_loss / nb_tr_steps
            accu_step = (n_correct * 100) / nb_tr_examples
            history["train_loss_steps"].append(loss_step)
            history["train_accu_steps"].append(accu_step / 100)
            log.success(f"\nTraining Loss per 2500 steps: {loss_step}")
            log.success(f"Training Accuracy per 2500 steps: {accu_step}")

    log.success(f'The Total Accuracy for Epoch {epoch + 1}: {(n_correct * 100) / nb_tr_examples}')
    epoch_loss = tr_loss / nb_tr_steps
    epoch_accu = (n_correct * 100) / nb_tr_examples
    history["train_loss"].append(epoch_loss)
    history["train_accu"].append(epoch_accu / 100)
    log.success(f"Training Loss Epoch: {epoch_loss}")
    log.success(f"Training Accuracy Epoch: {epoch_accu}")

    return


def valid(model, testing_loader, loss_function, device, log, history):
    model.eval()
    n_correct = 0;
    tr_loss = 0;
    nb_tr_steps = 0;
    nb_tr_examples = 0
    with torch.no_grad():
        for _, data in tqdm(enumerate(testing_loader, 0)):
            ids = data['ids'].to(device, dtype=torch.long)
            mask = data['mask'].to(device, dtype=torch.long)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
            targets = data['targets'].to(device, dtype=torch.long)
            outputs = model(ids, mask, token_type_ids).squeeze()
            loss = loss_function(outputs, targets)
            tr_loss += loss.item()
            big_idx = torch.max(outputs.data, dim=1)[1]
            n_correct += calculate_accuracy(big_idx, targets)

            nb_tr_steps += 1
            nb_tr_examples += targets.size(0)

            if _ % 500 == 0:
                loss_step = tr_loss / nb_tr_steps
                accu_step = (n_correct * 100) / nb_tr_examples
                log.success(f"\nValidation Loss per 500 steps: {loss_step}")
                log.success(f"Validation Accuracy per 500 steps: {accu_step}")
    epoch_loss = tr_loss / nb_tr_steps
    epoch_accuracy = (n_correct * 100) / nb_tr_examples
    history["valid_loss"].append(epoch_loss)
    history["valid_accu"].append(epoch_accuracy / 100)
    log.success(f"\nValidation Loss Epoch: {epoch_loss}")
    log.success(f"Validation Accuracy Epoch: {epoch_accuracy}")

    return epoch_loss, epoch_accuracy


def calculate_accuracy(predictions, targets):
    n_correct = (predictions == targets).sum().item()
    return n_correct


def start(dataset, log, EPOCH=1):
    torch.manual_seed(22544938)
    torch.cuda.manual_seed_all(22544938)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = 'cuda' if cuda.is_available() else 'cpu'

    MAX_LEN = 256
    TRAIN_BATCH_SIZE = 128
    VALID_BATCH_SIZE = 384
    EPOCHS = EPOCH
    LEARNING_RATE = 5e-05
    WEIGHT_DECAY = 0.05

    log.info("Initialising the Roberta Tokenizer from roberta-base")
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True)

    log.info("Splitting the dataset into training, testing splits at 80% / 20%")
    train_size = 0.8
    train_data = dataset.sample(frac=train_size, random_state=200)
    test_data = dataset.drop(train_data.index).reset_index(drop=True)
    train_data = train_data.reset_index(drop=True)

    log.success("FULL Dataset: {}".format(dataset.shape))
    log.success("TRAIN Dataset: {}".format(train_data.shape))
    log.success("TEST Dataset: {}".format(test_data.shape))

    training_set = EmotionData(train_data, tokenizer, MAX_LEN)
    testing_set = EmotionData(test_data, tokenizer, MAX_LEN)

    train_params = {'batch_size': TRAIN_BATCH_SIZE,
                    'shuffle': True,
                    'num_workers': 32
                    }

    test_params = {'batch_size': VALID_BATCH_SIZE,
                   'shuffle': True,
                   'num_workers': 32
                   }

    training_loader = DataLoader(training_set, **train_params)
    testing_loader = DataLoader(testing_set, **test_params)

    model = RobertaClass()
    model.to(device)

    class_labels = np.unique(dataset['y'])
    class_weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=dataset['y'])
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=0, factor=0.5)
    scaler = GradScaler(device=device)

    history = {"train_loss": [], "train_accu": [],
               "train_loss_steps": [], "train_accu_steps": [],
               "valid_loss": [], "valid_accu": []}

    for epoch in range(EPOCHS):
        train(model, training_loader, epoch, scaler, loss_function, optimizer, device, log, history)

        if not os.path.exists("models/"):
            log.warning("Models directory does not exist, creating directory")
            os.makedirs("models/")
        output_model_file = f'models/emotion_epoch{epoch + 1}.bin'

        if not os.path.exists("vocab/emotion/"):
            log.warning("Vocab directory does not exist, creating directory")
            os.makedirs("vocab/emotion/")
        output_vocab_file = 'vocab/emotion/'

        model_to_save = model
        torch.save(model_to_save, output_model_file)
        tokenizer.save_vocabulary(output_vocab_file)

        log.success(f'Emotion model for epoch {epoch + 1} saved')

        epoch_loss, acc = valid(model, testing_loader, loss_function, device, log, history)
        log.success("Accuracy on test data = %0.2f%%" % acc)

        scheduler.step(epoch_loss)
        log.info(f"Learning rate is set to {scheduler.get_last_lr()}")

    torch.cuda.empty_cache()
    log.success("Emotion model training is complete")
    return history
