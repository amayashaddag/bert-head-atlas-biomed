#%% Importing libraries

import datasets 
import torch 
import matplotlib.pyplot as plt
import seaborn as sns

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
TENSORS_PATH = "../../tensors"
INFERENCE_SET_PATH = "../../tensors/inference_data/"

# %% Loading inference set

inference_set = datasets.load_from_disk(INFERENCE_SET_PATH)
pprint(inference_set)

#%% Plotting heatmaps

import matplotlib.pyplot as plt
import seaborn as sns
import torch

def plot_focused_attention(att_tensor, tokens, layer=11, head=0, target_idx=0, window_size=10):
    special_tokens = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}
    valid_indices = [i for i, tok in enumerate(tokens) if tok not in special_tokens]
    clean_tokens = [tokens[i] for i in valid_indices]
    clean_matrix = att_tensor[layer, head][valid_indices, :][:, valid_indices].numpy()
    n_tokens = len(clean_tokens)
    if n_tokens > window_size:
        start = max(0, min(target_idx, n_tokens - window_size))
        end = start + window_size
        clean_matrix = clean_matrix[start:end, start:end]
        clean_tokens = clean_tokens[start:end]
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        clean_matrix,
        xticklabels=clean_tokens,
        yticklabels=clean_tokens,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        cbar=True
    )
    plt.title(f"Layer {layer+1}, Head {head+1} (Tokens {start} to {end-1})")
    plt.xlabel("Key Tokens (Attended To)")
    plt.ylabel("Query Tokens (Attending From)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
#%% Example

sample = inference_set[5]
sample_id = sample["id"]
pprint(sample, max_length=10)
bert_tok = AutoTokenizer.from_pretrained(BERT_BASE_CHECKPOINT)
tokens = bert_tok.convert_ids_to_tokens(sample["bert_input_ids"])
att_tensor = torch.load(f"{TENSORS_PATH}/bert/{sample_id}.pt")
plot_focused_attention(att_tensor, tokens, layer=11, head=11, window_size=10)

#%% 