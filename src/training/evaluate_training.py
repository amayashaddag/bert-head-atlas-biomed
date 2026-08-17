#%% Importing libraries 

import datasets 
import torch 
import evaluate
import numpy as np
import torch
import seqeval

from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification
from rich.pretty import pprint
from accelerate import Accelerator
from torch.utils.data import DataLoader

BERT_MODEL_PRETRAINED_PATH = "../../pretrained/bert_model/"
BIO_MODEL_PRETRAINED_PATH = "../../pretrained/bio_model/"
BERT_DATASET_PRETRAINED = "../../pretrained/bert_data/"
BIO_DATASET_PRETRAINED = "../../pretrained/bio_data/"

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


#%% Importing fine-tuned models and datasets 

bert_model = AutoModelForTokenClassification.from_pretrained(BERT_MODEL_PRETRAINED_PATH)
bert_tok = AutoTokenizer.from_pretrained(BERT_MODEL_PRETRAINED_PATH)
bert_data = datasets.load_from_disk(BERT_DATASET_PRETRAINED)

bio_model = AutoModelForTokenClassification.from_pretrained(BIO_MODEL_PRETRAINED_PATH)
bio_tok = AutoTokenizer.from_pretrained(BIO_MODEL_PRETRAINED_PATH)
bio_data = datasets.load_from_disk(BIO_DATASET_PRETRAINED)

seqeval_metric = evaluate.load("seqeval")

pprint("Models and datasets are imported")

#%% Eval functions

def test_data_loader(training_data, data_collator): 
    test_dl = DataLoader(
        training_data["test"],
        batch_size=16,
        shuffle=True,
        collate_fn=data_collator,
    )
    return test_dl

def evaluate_model(model, dl): 
    model.eval()
    accelerator = Accelerator()
    model, dl = accelerator.prepare(model, dl)
    all_predictions = []
    all_labels = []
    for batch in dl:
        with torch.no_grad(): 
            outputs = model(**batch) 
            logits = outputs.logits 
        predictions = torch.argmax(logits, dim=-1)
        gathered_preds, gathered_labels = accelerator.gather_for_metrics(
            (predictions, batch["labels"])
        )
        gathered_preds = gathered_preds.cpu().numpy()
        gathered_labels = gathered_labels.cpu().numpy()
        for pred_seq, label_seq in zip(gathered_preds, gathered_labels):
            pred_tags = []
            label_tags = []
            for p, l in zip(pred_seq, label_seq):
                if l != -100:
                    pred_tags.append(ID_TO_LABEL[p])
                    label_tags.append(ID_TO_LABEL[l])
            
            all_predictions.append(pred_tags)
            all_labels.append(label_tags)
    results = seqeval_metric.compute(
        predictions=all_predictions, 
        references=all_labels
    )
    return results
    
#%% Evaluating models 

bert_col = DataCollatorForTokenClassification(tokenizer=bert_tok)
bert_test_dl = test_data_loader(bert_data, bert_col)
bert_results = evaluate_model(bert_model, bert_test_dl)

pprint("F1 results for BERT")
pprint(bert_results)

bio_col = DataCollatorForTokenClassification(tokenizer=bio_tok)
bio_test_dl = test_data_loader(bio_data, bio_col)
bio_results = evaluate_model(bio_model, bio_test_dl)

pprint("F1 results for bioBERT")
pprint(bio_results)