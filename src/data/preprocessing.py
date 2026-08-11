#%% Importing libraries 

import datasets 
import transformers
import rich
import rich.pretty
import pandas

import dataset

NCBI_PATH = dataset.NCBI_DATASET_PATH
BC5CDR_PATH = dataset.BC5CDR_DATASET_PATH

PROCESSED_DATA_PATH = "../../dataset/processed/"

BERT_BASE_CHECKPOINT = "bert-base-uncased"
BIO_BERT_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

#%% Loading datasets from disk 

ncbi = datasets.load_from_disk(NCBI_PATH)
bc5cdr = datasets.load_from_disk(BC5CDR_PATH)

#%% Visualizing the datasets

rich.print("NCBI Disease Dataset:")
rich.pretty.pprint(ncbi["train"][0], max_length=10)

rich.print("\nBC5CDR Dataset:")
rich.pretty.pprint(bc5cdr["train"][0], max_length=10)

#%% Function for processing the datasets

def get_full_text_from_elt(elt, type):
    full_text = ""
    if type == dataset.NCBI_DATASET: 
        full_text = elt["title"] + "\n" + elt["abstract"]
    elif type == dataset.BC5CDR_DATASET: 
        for p in elt["passages"]: 
            if full_text == "": 
                full_text += p["text"]
            else:
                full_text += "\n" + p["text"]
    return full_text

def get_entities_from_elt(elt, type): 
    entities = []
    if type == dataset.NCBI_DATASET: 
        for e in elt["mentions"]: 
            entities.append({
                "offsets": e["offsets"],
                "type": "Disease",
            })
    elif type == dataset.BC5CDR_DATASET: 
        for p in elt["passages"]: 
            for e in p["entities"]: 
                entities.append({
                    "offsets": e["offsets"][0],
                    "type": e["type"]
                })
    return entities

def process_dataset(data, type, tokenizer): 
    tokenized_data = {}
    label_to_id = {
        "O": 0,
        "B-Chemical": 1,
        "I-Chemical": 2,
        "B-Disease": 3,
        "I-Disease": 4
    }
    for (label, d) in data.items(): 
        tokenized_data[label] = []
        for elt in d: 
            full_text = get_full_text_from_elt(elt, type)
            entities = get_entities_from_elt(elt, type)
            tokenized = tokenizer(
                full_text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=512
            )
            tokens = tokenizer.convert_ids_to_tokens(tokenized["input_ids"])
            offsets = tokenized["offset_mapping"]
            labels = []
            labels_ids = []
            current_entity_idx = None 
            for _, (start, end) in enumerate(offsets):
                if start == 0 and end == 0: 
                    labels.append("IGNORE")
                    labels_ids.append(-100)
                    continue
                current_label = "O"
                for entity_idx, e in enumerate(entities): 
                    e_start, e_end = e["offsets"]
                    if start >= e_start and end <= e_end:
                        if current_entity_idx != entity_idx: 
                            current_label = f"B-{e["type"]}" 
                            current_entity_idx = entity_idx
                        else: 
                            current_label = f"I-{e["type"]}"
                if current_label == "O": 
                    current_entity_idx = None 
                labels.append(current_label)
                labels_ids.append(label_to_id[current_label])
            tokenized_data[label].append({
                "input_ids": tokenized["input_ids"],
                "token_type_ids": tokenized["token_type_ids"],
                "attention_mask": tokenized["attention_mask"],
                "tokens" : tokens,
                "labels": labels_ids,
                "label_names": labels
            })
    return tokenized_data
    
#%% Loading tokenizers
bert_tokenizer = transformers.AutoTokenizer.from_pretrained(
    BERT_BASE_CHECKPOINT, 
    use_fast=True
)

bio_bert_tokenizer = transformers.AutoTokenizer.from_pretrained(
    BIO_BERT_CHECKPOINT,
    use_fast=True
)

#%% Processing datasets

processed_data = {
    "bert_ncbi": process_dataset(ncbi, dataset.NCBI_DATASET, bert_tokenizer),
    "bert_bc5cdr": process_dataset(bc5cdr, dataset.BC5CDR_DATASET, bert_tokenizer),
    "bio_ncbi": process_dataset(ncbi, dataset.NCBI_DATASET, bio_bert_tokenizer),
    "bio_bc5cdr": process_dataset(bc5cdr, dataset.BC5CDR_DATASET, bio_bert_tokenizer),
}

#%% Visualize BERT vs BioBERT tokenization

rich.pretty.pprint(processed_data["bert_ncbi"]["train"][0], max_length=10)
rich.pretty.pprint(processed_data["bio_ncbi"]["train"][0], max_length=10)

#%% Saving processed datasets

pd_processed_data = pandas.DataFrame(processed_data)
ds_processed_data = datasets.Dataset.from_pandas(pd_processed_data)

ds_processed_data.save_to_disk(PROCESSED_DATA_PATH)


