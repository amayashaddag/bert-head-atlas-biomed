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

ID_TO_LABEL = {
    0 : "O",
    1 : "B-Chemical",
    2 : "I-Chemical",
    3 : "B-Disease",
    4 : "I-Disease",
}

# %% Loading inference set

inference_set = datasets.load_from_disk(INFERENCE_SET_PATH)
pprint(inference_set)

#%% Entropy functions

def compute_svd_entropy(att_tensor, att_mask):
    att_mask = torch.tensor(att_mask, dtype=torch.float32)
    L, H, _, _ = att_tensor.shape
    effective_ranks = torch.zeros(L, H)
    for l in range(L):
        for h in range(H):
            valid_idx = att_mask.bool()
            mat = att_tensor[l, h][valid_idx, :][:, valid_idx]
            S_vals = torch.linalg.svdvals(mat) 
            S_norm = S_vals / (S_vals.sum() + 1e-12)
            log_s = torch.zeros_like(S_norm)
            nonzero = S_norm > 0
            log_s[nonzero] = torch.log(S_norm[nonzero])
            entropy_s = -torch.sum(S_norm * log_s)
            effective_ranks[l, h] = torch.exp(entropy_s)
    return effective_ranks

def compute_all_svd_entropy(inference_set, model_name):
    effective_ranks = []
    for i in tqdm(range(len(inference_set)), desc=f"Computing SVD entropy for {model_name.upper()}"):
        sample = inference_set[i]
        att_tensor = torch.load(f"{TENSORS_PATH}/{model_name}/{sample['id']}.pt")
        att_mask = sample[f"{model_name}_attention_mask"]
        effective_ranks.append(compute_svd_entropy(att_tensor, att_mask))
    return torch.stack(effective_ranks)

#%% Computing SVD entropy for BERT

bert_svd_entropy = compute_all_svd_entropy(inference_set, "bert")
bert_mean_eff_rank = bert_svd_entropy.mean(dim=0)

pprint(f"Effective rank per head for BERT")
pprint(bert_mean_eff_rank)

#%% Computing SVD entropy for BIO

bio_svd_entropy = compute_all_svd_entropy(inference_set, "bio")
bio_mean_eff_rank = bio_svd_entropy.mean(dim=0)

pprint(f"Effective rank per head for BIO")
pprint(bio_mean_eff_rank)

#%% Heatmap of SVD entropy per head

def plot_svd_entropy_heatmaps(bert_eff_rank, bio_eff_rank):
    bert_eff_rank, bio_eff_rank = bert_eff_rank.cpu().numpy(), bio_eff_rank.cpu().numpy()
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, eff_rank, title in zip(axes, [bert_eff_rank, bio_eff_rank], ["BERT", "BioMedBERT"]):
        sns.heatmap(
            eff_rank,
            ax=ax,
            cmap="viridis",
            xticklabels=[f"H{i}" for i in range(eff_rank.shape[1])],
            yticklabels=[f"L{i}" for i in range(eff_rank.shape[0])],
            cbar=True,
        )
        ax.set_title(title)
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
    plt.tight_layout()
    plt.show()

#%% Plotting the heatmaps

plot_svd_entropy_heatmaps(bert_mean_eff_rank, bio_mean_eff_rank)

#%% Entity attention function

def compute_entity_attention(att_tensor, labels): 
    valid_mask = torch.tensor([l != -100 for l in labels], dtype=torch.bool)
    entity_mask = torch.tensor([
        1 if (l != -100 and ID_TO_LABEL.get(l, "O") != "O") else 0 
        for l in labels
    ], dtype=torch.bool)
    valid_att = att_tensor[:, :, valid_mask, :][:, :, :, valid_mask]
    valid_entity_mask = entity_mask[valid_mask]
    attn_to_entities = valid_att[:, :, :, valid_entity_mask].sum(dim=-1)
    total_valid_attn = valid_att.sum(dim=-1)
    entity_attention_fraction = (attn_to_entities / total_valid_attn).mean(dim=-1)
    return entity_attention_fraction

def compute_all_entity_attention(inference_set, model_name): 
    entity_attentions = []
    for i in tqdm(range(len(inference_set)), desc=f"Computing entity attention for {model_name.upper()}"):
        sample = inference_set[i]
        att_tensor = torch.load(f"{TENSORS_PATH}/{model_name}/{sample['id']}.pt")
        labels = sample.get(f"{model_name}_labels", sample.get("labels"))
        entity_attn = compute_entity_attention(att_tensor, labels)
        entity_attentions.append(entity_attn)
    return torch.stack(entity_attentions)

#%% Computing entity attention for BERT

bert_entity_attn = compute_all_entity_attention(inference_set, "bert")
bert_mean_entity_attn = bert_entity_attn.mean(dim=0)

pprint("Entity attention fraction per head for BERT")
pprint(bert_mean_entity_attn)

#%% Computing entity attention for BIO

bio_entity_attn = compute_all_entity_attention(inference_set, "bio")
bio_mean_entity_attn = bio_entity_attn.mean(dim=0)

pprint("Entity attention fraction per head for BIO")
pprint(bio_mean_entity_attn)

#%% Heatmap of Entity Attention per head

def plot_entity_attention_heatmaps(bert_attn, bio_attn):
    bert_attn, bio_attn = bert_attn.cpu().numpy(), bio_attn.cpu().numpy()
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, attn, title in zip(axes, [bert_attn, bio_attn], ["BERT", "BioMedBERT"]):
        sns.heatmap(
            attn,
            ax=ax,
            cmap="Blues",
            xticklabels=[f"H{i}" for i in range(attn.shape[1])],
            yticklabels=[f"L{i}" for i in range(attn.shape[0])],
            cbar=True,
        )
        ax.set_title(f"{title}")
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
    plt.tight_layout()
    plt.show()
    
#%%

plot_entity_attention_heatmaps(bert_mean_entity_attn, bio_mean_entity_attn)

#%% Effective Rank vs Entity Attention

def plot_erank_vs_entity_attention(bert_rank, bert_attn, bio_rank, bio_attn):
    plt.figure(figsize=(9, 6))
    x_bert, y_bert = bert_rank.cpu().numpy().flatten(), bert_attn.cpu().numpy().flatten()
    x_bio, y_bio = bio_rank.cpu().numpy().flatten(), bio_attn.cpu().numpy().flatten()
    plt.scatter(x_bert, y_bert, alpha=0.6, color="purple", label="BERT", edgecolors="none", s=50)
    plt.scatter(x_bio, y_bio, alpha=0.6, color="teal", label="BioMedBERT", edgecolors="none", s=50)
    plt.xlabel("Effective Rank")
    plt.ylabel("Attention")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

#%%

plot_erank_vs_entity_attention(
    bert_mean_eff_rank, bert_mean_entity_attn,
    bio_mean_eff_rank, bio_mean_entity_attn
)