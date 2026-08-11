#%% Importing libraries

import datasets 
import tqdm 
import os
import torch
import evaluate
import sklearn
import matplotlib.pyplot as plt

from rich.pretty import pprint
from datasets import concatenate_datasets
from accelerate import Accelerator
from transformers import AutoTokenizer, BertForTokenClassification, DataCollatorForTokenClassification, get_scheduler
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROCESSED_DATA_PATH = "../../dataset/processed/"
SHUFFLE_SEED = 67
DATASETS_SPLIT = ["train", "test", "validation"]
BERT_BASE_CHECKPOINT = "bert-base-uncased"
BIO_BERT_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

LABEL_TO_ID = {
    "O": 0,
    "B-Chemical": 1,
    "I-Chemical": 2,
    "B-Disease": 3,
    "I-Disease": 4
}

ID_TO_LABEL = {
    0 : "O",
    1 : "B-Chemical",
    2 : "I-Chemical",
    3 : "B-Disease",
    4 : "I-Disease",
}

#%% Loading and shuffling the processed data 

bert_ncbi = datasets.load_from_disk(os.path.join(PROCESSED_DATA_PATH, "bert_ncbi"))
bert_bc5cdr = datasets.load_from_disk(os.path.join(PROCESSED_DATA_PATH, "bert_bc5cdr"))

bio_ncbi = datasets.load_from_disk(os.path.join(PROCESSED_DATA_PATH, "bio_ncbi"))
bio_bc5cdr = datasets.load_from_disk(os.path.join(PROCESSED_DATA_PATH, "bio_bc5cdr"))

bert_training_data = datasets.DatasetDict()
bio_training_data = datasets.DatasetDict()

columns_to_remove = ["tokens", "label_names"]

bert_training_data.set_format(type="torch")
bio_training_data.set_format(type="torch")

for label in DATASETS_SPLIT: 
    bert_training_data[label] = concatenate_datasets([
        bert_ncbi[label],
        bert_bc5cdr[label]
    ]).shuffle(seed=SHUFFLE_SEED).remove_columns(columns_to_remove)
    
    bio_training_data[label] = concatenate_datasets([
        bio_ncbi[label],
        bio_bc5cdr[label]
    ]).shuffle(seed=SHUFFLE_SEED).remove_columns(columns_to_remove)

#%% Visualising final training sets 

pprint(bert_training_data)
pprint(bio_training_data)

pprint(bert_training_data["test"].features)
pprint(bert_training_data["train"].features)

#%% Loading BERT model

bert_model = BertForTokenClassification.from_pretrained(
    BERT_BASE_CHECKPOINT,
    num_labels=5,
    label2id=LABEL_TO_ID,
    id2label=ID_TO_LABEL
)

#%% Data loaders

tokenizer = AutoTokenizer.from_pretrained(BERT_BASE_CHECKPOINT)
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

train_dl = DataLoader(
    bert_training_data["train"],
    batch_size=16,
    shuffle=True,
    collate_fn=data_collator,
)

eval_dl = DataLoader(
    bert_training_data["validation"],
    batch_size=16,
    collate_fn=data_collator,
)

#%% Accelerator

accelerator = Accelerator()
optimizer = AdamW(bert_model.parameters(), lr=3e-5)
model, optimizer, train_dl, eval_dl = accelerator.prepare(
    bert_model, 
    optimizer,
    train_dl,
    eval_dl
)
num_epochs = 5
num_training_steps = num_epochs * len(train_dl)
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps
)
progress_bar = tqdm.tqdm(range(num_training_steps))
metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

#%% Training loop for BERT

train_losses = []
eval_losses = []

for epoch in range(num_epochs):
    bert_model.train()
    epoch_train_loss = 0.0
    num_train_batches = 0
     
    for batch in train_dl: 
        outputs = bert_model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
        epoch_train_loss += loss.item()
        num_train_batches += 1
        
    avg_train_loss = epoch_train_loss / num_train_batches
    train_losses.append(avg_train_loss)
        
    bert_model.eval()
    
    all_predictions = []
    all_labels = []
    epoch_eval_loss = 0.0
    num_eval_batches = 0
    
    for batch in eval_dl: 
        with torch.no_grad(): 
            outputs = bert_model(**batch)
            
        epoch_eval_loss += outputs.loss.item()
        num_eval_batches += 1
        
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        gathered_preds, gathered_labels = accelerator.gather_for_metrics(
            (predictions, batch["labels"])
        )
        mask = gathered_labels != -100
        all_predictions.append(gathered_preds[mask])
        all_labels.append(gathered_labels[mask])
    
    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)
    
    avg_eval_loss = epoch_eval_loss / num_eval_batches
    eval_losses.append(avg_eval_loss)    

    if accelerator.is_main_process:
        accuracy_results = metric.compute(
            predictions=all_predictions,
            references=all_labels,
        )
        f1_results = f1_metric.compute(
            predictions=all_predictions,
            references=all_labels,
            average="weighted",
        )
        print(
            f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
            f"Eval Loss: {avg_eval_loss:.4f} | "
            f"Accuracy: {accuracy_results['accuracy']:.4f} | "
            f"F1: {f1_results['f1']:.4f}"
        )

#%% Plotting train and eval loss

if accelerator.is_main_process:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, marker="o", label="Train Loss")
    plt.plot(range(1, num_epochs + 1), eval_losses, marker="o", label="Eval Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Evaluation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

#%% Evaluation on test set for BERT model

test_dl = DataLoader(
    bert_training_data["test"],
    batch_size=16,
    shuffle=True,
    collate_fn=data_collator,
)
test_dl = accelerator.prepare(test_dl)
all_predictions = []
all_labels = []
test_loss = 0.0
num_test_batches = 0

bert_model.eval()

for batch in test_dl: 
    with torch.no_grad():
        outputs = bert_model(**batch)
    test_loss += outputs.loss.item()
    num_test_batches += 1
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    gathered_preds, gathered_labels = accelerator.gather_for_metrics(
        (predictions, batch["labels"])
    )
    mask = gathered_labels != -100
    all_predictions.append(gathered_preds[mask])
    all_labels.append(gathered_labels[mask])    

avg_test_loss = test_loss / num_test_batches
all_predictions = torch.cat(all_predictions)
all_labels = torch.cat(all_labels)

if accelerator.is_main_process:
    accuracy_results = metric.compute(
        predictions=all_predictions,
        references=all_labels,
    )
    f1_results = f1_metric.compute(
        predictions=all_predictions,
        references=all_labels,
        average="weighted",
    )
    print(f"Test Loss: {avg_test_loss:.4f} | "
          f"Accuracy: {accuracy_results['accuracy']:.4f} | "
          f"F1: {f1_results['f1']:.4f}")
    
#%% Inference example 

text = "Aspirin is commonly used to treat headaches and reduce inflammation, but patients with hepatitis or renal failure should avoid ibuprofen."

inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}

model.eval()
with torch.no_grad():
    outputs = model(**inputs)

predictions = torch.argmax(outputs.logits, dim=-1)[0]
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

for token, pred_id in zip(tokens, predictions):
    label = ID_TO_LABEL[pred_id.item()]
    if label != "O":
        print(f"{token:15s} -> {label}")