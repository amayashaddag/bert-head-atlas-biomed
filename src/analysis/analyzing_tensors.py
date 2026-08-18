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
bert_tok = AutoTokenizer.from_pretrained(BIO_BERT_CHECKPOINT)
tokens = bert_tok.convert_ids_to_tokens(sample["bio_input_ids"])
att_tensor = torch.load(f"{TENSORS_PATH}/bio/{sample_id}.pt")
plot_focused_attention(att_tensor, tokens, layer=11, head=11, window_size=10)

#%% Entropy functions

def compute_entropy(att_tensor, att_mask):
    att_mask = torch.tensor(att_mask)
    mask_2d = att_mask.unsqueeze(0) * att_mask.unsqueeze(1)
    att_masked = att_tensor * mask_2d.unsqueeze(0).unsqueeze(0)
    sum_att = att_masked.sum(dim=-1, keepdim=True)
    res_norm = att_masked / (sum_att + 1e-12)
    log_prob = torch.zeros_like(res_norm)
    nonzero_idx = res_norm > 0
    log_prob[nonzero_idx] = torch.log(res_norm[nonzero_idx])
    entropy_per_token = -torch.sum(res_norm * log_prob, dim=-1)
    entropy_masked = entropy_per_token * att_mask.unsqueeze(0).unsqueeze(0)
    num_valid_tokens = att_mask.sum()
    mean_entropy = entropy_masked.sum(dim=-1) / num_valid_tokens
    max_entropy = torch.log(num_valid_tokens)
    normalized_entropy = mean_entropy / (max_entropy + 1e-12)
    return normalized_entropy

def extract_att_tensors(inference_set, model_name, start, end): 
    att_tensors = []
    for i in range(start, end): 
        sample = inference_set[i]
        sample_id = sample["id"]
        att_tensor = torch.load(f"{TENSORS_PATH}/{model_name}/{sample_id}.pt")
        att_tensors.append(att_tensor)
    return att_tensors

def compute_all_entropy(inference_set, model_name):
    size = 533
    parts = 20
    rem = size
    part_size = size // parts + 1
    current = 0
    tqdm_bar = tqdm(range(parts), desc=f"Computing entropy for {model_name.upper()} model")
    entropy_res = []
    for _ in tqdm_bar:
        if rem <= 0: 
            break
        real_part_size = min(rem, part_size)
        rem -= real_part_size
        att_tensors = extract_att_tensors(
            inference_set,
            model_name, 
            current, 
            current + real_part_size
        )
        for i in range(len(att_tensors)): 
            att_tensor = att_tensors[i]
            att_mask = inference_set[current + i][f"{model_name}_attention_mask"]
            entropy = compute_entropy(att_tensor, att_mask)
            entropy_res.append(entropy)
        current += real_part_size
        tqdm_bar.set_postfix({"sample": current, "total": size})
    return entropy_res
    
#%% Computing entropy for BERT

bert_entropy_res = compute_all_entropy(inference_set, "bert")
bert_entropy_res = torch.stack(bert_entropy_res)
bert_entropy = torch.mean(bert_entropy_res, dim=0)  

pprint(f"Entropie calculée pour le modèle BERT")
pprint(bert_entropy, max_length=10)

#%% Computing entropy for BIO

bio_entropy_res = compute_all_entropy(inference_set, "bio")
bio_entropy_res = torch.stack(bio_entropy_res)
bio_entropy = torch.mean(bio_entropy_res, dim=0)  
 
pprint(f"Entropie calculée pour le modèle BIO")
pprint(bio_entropy, max_length=10)

#%% Functions for plotting entropy heat maps

def plot_entropy_heatmaps(bert_entr, bio_entr): 
    bert_entr, bio_entr = bert_entr.cpu().numpy(), bio_entr.cpu().numpy()
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        bert_entr,
        ax=axes[0],
        vmin=0,
        vmax=1.0,
        cmap="viridis",
        xticklabels=[f"$L_{{{i}}}$" for i in range(12)],
        yticklabels=[f"$H_{{{i}}}$" for i in range(12)],
    )
    sns.heatmap(
        bio_entr,
        ax=axes[1],
        vmin=0,
        vmax=1.0,
        cmap="viridis",
        xticklabels=[f"$L_{{{i}}}$" for i in range(12)],
        yticklabels=[f"$H_{{{i}}}$" for i in range(12)],
    )
    axes[0].set_title("BERT")
    axes[1].set_title("biomedBERT")
    
#%% Plotting the heat map 

plot_entropy_heatmaps(bert_entropy, bio_entropy)