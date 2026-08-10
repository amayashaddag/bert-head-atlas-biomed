#%% Importing libraries 

import datasets 
import transformers

NCBI_DISEASE_DATASET = "bigbio/ncbi_disease"
BC5CDR_DATASET = "bigbio/bc5cdr"

NCBI_DISEASE_DATASET_PATH = "../../data/processed/ncbi_disease"
BC5CDR_DATASET_PATH = "../../data/processed/bc5cdr"

#%% Downloading the datasets 

ncbi = datasets.load_dataset(
    NCBI_DISEASE_DATASET,
    trust_remote_code=True
)
bc5cdr = datasets.load_dataset(
    BC5CDR_DATASET,
    trust_remote_code=True
)

#%% Saving the raw datasets to disk

ncbi.save_to_disk(NCBI_DISEASE_DATASET_PATH) # type: ignore
bc5cdr.save_to_disk(BC5CDR_DATASET_PATH) # type: ignore