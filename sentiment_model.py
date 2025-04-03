# Python program modified for the Synoptic Project
# Modified by Jakub Swiniarski 
# ID: 22544938
# Original : https://colab.research.google.com/github/DhavalTaunk08/NLP_scripts/blob/master/sentiment_analysis_using_roberta.ipynb#scrollTo=XYZ7YuJ5InOS

import os

import numpy as np
import torch
from sklearn.utils import compute_class_weight
from torch import cuda
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer


class SentimentData(Dataset):
    map = {'negative': 0, 'neutral': 1, 'positive': 2}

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
        self.classifier = torch.nn.Linear(768, 3)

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
def train(model, training_loader, epoch, scaler, loss_function, optimizer, device, log, periodic, history):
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

        if _ % periodic == 0:
            loss_step = tr_loss / nb_tr_steps
            accu_step = (n_correct * 100) / nb_tr_examples
            history["loss"].append(loss_step)
            history["accuracy"].append(accu_step / 100)
            log.success(f"\nTraining Loss per 10% of dataset: {loss_step}")
            log.success(f"Training Accuracy per 10% of dataset: {accu_step}")

    log.success(f'The Total Accuracy for Epoch {epoch + 1}: {(n_correct * 100) / nb_tr_examples}')
    epoch_loss = tr_loss / nb_tr_steps
    epoch_accu = (n_correct * 100) / nb_tr_examples
    log.success(f"Training Loss Epoch: {epoch_loss}")
    log.success(f"Training Accuracy Epoch: {epoch_accu}")

    return


def valid(model, testing_loader, loss_function, device, log, periodic, history):
    model.eval()
    n_correct = 0
    tr_loss = 0
    nb_tr_steps = 0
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

            if _ % periodic == 0:
                loss_step = tr_loss / nb_tr_steps
                accu_step = (n_correct * 100) / nb_tr_examples
                log.success(f"\nValidation Loss per 10% of validation dataset: {loss_step}")
                log.success(f"Validation Accuracy per 10% of validation dataset: {accu_step}")
                history["valid_loss"].append(loss_step)
                history["valid_accuracy"].append(accu_step / 100)

    epoch_loss = tr_loss / nb_tr_steps
    epoch_accuracy = (n_correct * 100) / nb_tr_examples
    log.success(f"\nValidation Loss Epoch: {epoch_loss}")
    log.success(f"Validation Accuracy Epoch: {epoch_accuracy}")

    return epoch_loss, epoch_accuracy


def calculate_accuracy(predictions, targets):
    n_correct = (predictions == targets).sum().item()
    return n_correct


def get_predictions(model, data_loader, device):
    model = model.eval()

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for _, data in tqdm(enumerate(data_loader, 0)):
            ids = data['ids'].to(device, dtype=torch.long)
            mask = data['mask'].to(device, dtype=torch.long)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
            targets = data['targets'].to(device, dtype=torch.long)
            outputs = model(ids, mask, token_type_ids).squeeze()

            # Get the predicted class index
            preds = torch.max(outputs.data, dim=1)[1]

            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())

    return np.array(all_targets), np.array(all_predictions)


def start(dataset, log, EPOCH=1):
    torch.manual_seed(22544938)
    torch.cuda.manual_seed_all(22544938)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = 'cuda' if cuda.is_available() else 'cpu'

    # Defining some key variables that will be used later on in the training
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

    train_periodic = int(train_data.shape[0] / TRAIN_BATCH_SIZE / 10)
    log.success("Training Interval: {}".format(train_periodic))
    test_periodic = int(test_data.shape[0] / VALID_BATCH_SIZE / 10)
    log.success("Testing Interval: {}".format(test_periodic))

    training_set = SentimentData(train_data, tokenizer, MAX_LEN)
    testing_set = SentimentData(test_data, tokenizer, MAX_LEN)

    train_params = {'batch_size': TRAIN_BATCH_SIZE,
                    'shuffle': True,
                    'num_workers': 16
                    }

    test_params = {'batch_size': VALID_BATCH_SIZE,
                   'shuffle': True,
                   'num_workers': 16
                   }

    training_loader = DataLoader(training_set, **train_params)
    testing_loader = DataLoader(testing_set, **test_params)

    model = RobertaClass()
    model.to(device)

    class_labels = np.unique(dataset['y'])
    class_weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=dataset['y'])
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    # Creating the loss function and optimizer
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=0, factor=0.5)

    scaler = GradScaler(device=device)
    history = {"loss": [], "accuracy": [], "valid_loss": [], "valid_accuracy": []}

    for epoch in range(EPOCHS):
        train(model, training_loader, epoch, scaler, loss_function, optimizer, device, log, train_periodic, history)

        if not os.path.exists("models/"):
            log.warning("Models directory does not exist, creating directory")
            os.makedirs("models/")
        output_model_file = f'models/sentiment_epoch{epoch + 1}.bin'

        if not os.path.exists("vocab/sentiment/"):
            log.warning("Vocab directory does not exist, creating directory")
            os.makedirs("vocab/sentiment/")
        output_vocab_file = 'vocab/sentiment/'

        model_to_save = model
        torch.save(model_to_save, output_model_file)
        tokenizer.save_vocabulary(output_vocab_file)

        log.success(f'Sentiment model for epoch {epoch + 1} saved')

        epoch_loss, acc = valid(model, testing_loader, loss_function, device, log, test_periodic, history)
        log.success("Accuracy on test data = %0.2f%%" % acc)

        scheduler.step(epoch_loss)
        log.info(f"Learning rate is set to {scheduler.get_last_lr()}")

    log.info("Clearing GPU VRAM after final model is saved")
    torch.cuda.empty_cache()

    log.success("Sentiment model training is complete")
    return history, model, testing_loader
