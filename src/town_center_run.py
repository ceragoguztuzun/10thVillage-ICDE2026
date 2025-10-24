import os
import torch
import pandas as pd
from tqdm import tqdm

from src.helpers.display import display_data
from src.questions import hassles
from src.soul import villager_talks_thinking

import pandas as pd
from tqdm import tqdm

from src.helpers.display import display_data
from src.questions import hassles
from src.villagers import create_villagers
from src.town_center import (
    cross_villager_hassles,
    chunk_data,
    process_chunks,
    load_all_processed_chunks,
    parse_villager_responses,
)
from src.generate_dummy_jsonl import import_from_real_dataframe



device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


#create_villagers()
# Load and display the generated villager data
villager_data = pd.read_csv("./data/output/villagers.csv")
#display_data(villager_data)

# hassles = hassles[:10]
print(f"Number of hussles available: {len(hassles)}")

villager_cross = cross_villager_hassles(villager_data, hassles)
print(villager_cross.shape)

chunk_data(data=villager_cross, output_dir="./data/output/chunks")

process_chunks(
    input_dir="./data/output/chunks",
    processed_dir="./data/output/chunks_processed",
)


#end of program