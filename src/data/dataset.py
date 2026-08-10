#%% Importing libraries 

import datasets 

NCBI_DATASET = "bigbio/ncbi_disease"
BC5CDR_DATASET = "bigbio/bc5cdr"

NCBI_DATASET_PATH = "../../dataset/raw/ncbi"
BC5CDR_DATASET_PATH = "../../dataset/raw/bc5cdr"

#%% Downloading the datasets 

ncbi = datasets.load_dataset(
    NCBI_DATASET,
    trust_remote_code=True
)
bc5cdr = datasets.load_dataset(
    BC5CDR_DATASET,
    trust_remote_code=True
)

#%% Saving the raw datasets to disk

ncbi.save_to_disk(NCBI_DATASET_PATH) # type: ignore
bc5cdr.save_to_disk(BC5CDR_DATASET_PATH) # type: ignore