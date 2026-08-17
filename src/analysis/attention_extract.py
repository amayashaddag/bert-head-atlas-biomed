#%% Importing libraries 

import datasets 
import torch 

from rich.pretty import pprint
from transformers import AutoTokenizer, AutoModelForTokenClassification
from datasets import Dataset
from pathlib import Path
from tqdm.auto import tqdm

BERT_TEST_DATASET = "../../pretrained/bert_data/"
BIO_TEST_DATASET = "../../pretrained/bio_data/"
BERT_BASE_CHECKPOINT = "bert-base-uncased"
BIO_BERT_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
BERT_MODEL_PRETRAINED_PATH = "../../pretrained/bert_model/"
BIO_MODEL_PRETRAINED_PATH = "../../pretrained/bio_model/"
TENSORS_PATH = "../../tensors/"
INFERENCE_SET_PATH = "../../tensors/inference_data/"

ID_TO_LABEL = {
    0 : "O",
    1 : "B-Chemical",
    2 : "I-Chemical",
    3 : "B-Disease",
    4 : "I-Disease",
}

#%% Loading the test sets 

bert_data = datasets.load_from_disk(BERT_TEST_DATASET)["test"]
bert_tok = AutoTokenizer.from_pretrained(BERT_BASE_CHECKPOINT)

bio_data = datasets.load_from_disk(BIO_TEST_DATASET)["test"]
bio_tok = AutoTokenizer.from_pretrained(BIO_BERT_CHECKPOINT)

pprint(bert_data[0], max_length=10)
pprint(bio_data[0], max_length=10)

#%% Constructing the inference set 

rows = []
bio_label_lookup = {tuple(elt["input_ids"]): elt["labels"] for elt in bio_data}
id = 0
for bert_elt in bert_data: 
    bert_ids = bert_elt["input_ids"]
    bert_raw_labels = [ID_TO_LABEL[l] for l in bert_elt["labels"] if l != -100]
    raw_text = bert_tok.decode(bert_ids, skip_special_tokens=True)
    bio_elt = bio_tok(
        raw_text,
        truncation=True,
        max_length=512,
    )
    bio_labels = bio_label_lookup.get(tuple(bio_elt["input_ids"]))
    if bio_labels is None: 
        continue
    bio_raw_labels = [ID_TO_LABEL[l] for l in bio_labels if l != -100]
    rows.append({
        "raw_text": raw_text,
        "id": id,
        
        "bert_input_ids": bert_ids,
        "bert_attention_mask": bert_elt["attention_mask"],
        "bert_labels": bert_elt["labels"],
        "bert_raw_labels": bert_raw_labels,
        
        "bio_input_ids": bio_elt["input_ids"],
        "bio_attention_mask": bio_elt["attention_mask"],
        "bio_labels": bio_labels,
        "bio_raw_labels": bio_raw_labels,
    })
    id += 1
inference_set = Dataset.from_list(rows)  
  
#%% Visualizing  

pprint(inference_set)
pprint(inference_set[0], max_length=10)

#%% Loading fine-tuned models 

bert_model = AutoModelForTokenClassification.from_pretrained(
    BERT_MODEL_PRETRAINED_PATH,
    attn_implementation="eager"
)

bio_model = AutoModelForTokenClassification.from_pretrained(
    BIO_MODEL_PRETRAINED_PATH,
    attn_implementation="eager"
)

bert_model.eval()
bio_model.eval()

#%% Extracting attention tensors

def extract_attention_tensors(model, inference_set, model_name, writing_path):
    output_dir = Path(writing_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    for elt in tqdm(inference_set, desc=f"Extracting {model_name} attentions"): 
        sample_id = elt["id"]
        input_ids = torch.tensor([elt[f"{model_name}_input_ids"]], device=device)
        attention_mask = torch.tensor([elt[f"{model_name}_attention_mask"]], device=device)
        with torch.no_grad(): 
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
            )
        if outputs.attentions is None:
            raise ValueError(f"Model failed to return attentions. Check model configuration.")
        att_tensor = torch.stack(outputs.attentions, dim=0).squeeze(1)
        file_path = output_dir / f"{sample_id}.pt"
        torch.save(att_tensor.cpu(), file_path)
        
#%% Executing the extraction 

extract_attention_tensors(bert_model, inference_set, "bert", "../../tensors/bert")
extract_attention_tensors(bio_model, inference_set, "bio", "../../tensors/bio")

#%% Saving inference set 

inference_set.save_to_disk(INFERENCE_SET_PATH)