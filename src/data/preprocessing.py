#%% Importing libraries 

import datasets 
import transformers
import rich

import dataset

NCBI_DISEASE_PATH = "../../data/processed/ncbi_disease"
BC5CDR_PATH = "../../data/processed/bc5cdr"

BERT_BASE_CHECKPOINT = "bert-base-uncased"

#%% Loading datasets from disk 

ncbi = datasets.load_from_disk(NCBI_DISEASE_PATH)
bc5cdr = datasets.load_from_disk(BC5CDR_PATH)

#%% Visualizing the datasets

rich.print("NCBI Disease Dataset:")
rich.print(ncbi["train"][0])

rich.print("\nBC5CDR Dataset:")
rich.print(bc5cdr["train"][0])

#%% Processing the datasets

def word_level_tonekize_ncbi(ncdi): 
    ncbi_word = {}
    
    for (label, ds) in ncdi.items(): 
        ncbi_word[label] = []
        
        for elt in ds:
            elt = ds[0]
            title = elt["title"]
            abstract = elt["abstract"]
            mentions = elt["mentions"]
            text = title + " " + abstract
            text_splitted = text.split()
            mentions_splitted = []
            offset = 0
            
            for w in text_splitted:
                begin, end = offset, offset + len(w)
                target = [begin, end]
                if any(m['offsets'][0] <= target[0] and target[1] <= m['offsets'][1] for m in mentions): 
                    mentions_splitted.append("Disease")
                else: 
                    mentions_splitted.append(None)
                offset += len(w) + 1

            ncbi_word[label].append({
                "text": text,
                "text_splitted": text_splitted,
                "mentions_splitted": mentions_splitted
            })
            
    return ncbi_word

def word_level_tokenize_bc5cdr(bc5cdr): 
    bc5cdr_word = {}
    
    for (label, ds) in bc5cdr.items():
        bc5cdr_word[label] = []
        
        for elt in ds:
            passages = elt["passages"]
            text = ""
            text_splitted = []
            mentions_splitted = []
            
            
            
            for p in passages: 
                text_one = p["text"]
                text_splitted_one = text_one.split()
                mentions_splitted_one = []
                
                for w in text_splitted_one: 
                    begin, end = offset, offset + len(w)
                    target = [begin, end]
                    mentions = p["entities"]
                    
                    if any(m['offsets'][0][0] <= target[0] and target[1] <= m['offsets'][0][1] for m in mentions): 
                        m = next(m for m in mentions if m['offsets'][0][0] <= target[0] and target[1] <= m['offsets'][0][1])
                        rich.print(text_one[begin : end], target)
                        rich.print(m)
                        mentions_splitted_one.append(m["type"])
                    else: 
                        mentions_splitted_one.append(None)
                    offset += len(w) + 1
                    
                text += text_one 
                text_splitted += (text_splitted_one)
                mentions_splitted += (mentions_splitted_one)
            
            bc5cdr_word[label].append({
                "text": text,
                "text_splitted": text_splitted,
                "mentions_splitted": mentions_splitted
            })
                    
    return bc5cdr_word

word_level_tokenize_bc5cdr(bc5cdr)
                    
        
    


