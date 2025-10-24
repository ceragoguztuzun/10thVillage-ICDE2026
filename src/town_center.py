import os
import re
import logging

import pandas as pd
from tqdm import tqdm

from src.soul import villager_talks_thinking
from src.helpers.log import get_handler

handler = get_handler()

log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)


def cross_villager_hassles(
    villager_data: pd.DataFrame,
    hassles: list[str],
) -> pd.DataFrame:
    """
    Create a cross join between villager_data and a list of hassles.

    Each villager gets every hassle.
    """
    log.debug("Creating cross join between villagers and hassles...")
    hassles_df = pd.DataFrame({"hassle": hassles})
    villager_cross = (
        villager_data.assign(key=1)
        .merge(hassles_df.assign(key=1), on="key")
        .drop("key", axis=1)
    )
    return villager_cross


def chunk_data(
    data: pd.DataFrame,
    output_dir: str,
    chunk_size: int = 100,
    file_prefix: str = "chunk",
):
    """
    Split a DataFrame into smaller chunks and save each chunk as CSV files.

    Args:
        data: DataFrame to chunk.
        output_dir: Folder where chunks will be saved.
        chunk_size: Number of rows per chunk.
        file_prefix: Prefix for chunk filenames.
    """
    os.makedirs(output_dir, exist_ok=True)
    if os.listdir(output_dir):
        log.error(
            f"Output directory '{output_dir}' is not empty. Aborting to avoid overwriting."
        )
        return

    total_rows = len(data)
    num_chunks = (total_rows + chunk_size - 1) // chunk_size  # ceil division

    for i in tqdm(range(num_chunks), desc="Saving chunks"):
        start = i * chunk_size
        end = min(start + chunk_size, total_rows)
        chunk = data.iloc[start:end]

        file_path = os.path.join(output_dir, f"{file_prefix}_{i+1:06d}.csv")
        chunk.to_csv(file_path, index=False)

    log.info(f"\n✅ Completed: {num_chunks} chunks saved in '{output_dir}'")


def process_chunks(
    input_dir: str,
    processed_dir: str = "chunks_processed",
):

    os.makedirs(processed_dir, exist_ok=True)

    # Get list of input and already-processed files
    input_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".csv"))
    processed_files = set(os.listdir(processed_dir))

    # Calculate progress statistics
    total_chunks = len(input_files)
    processed_count = len(
        [
            f
            for f in input_files
            if f.replace(".csv", "_processed.csv") in processed_files
        ]
    )
    remaining = total_chunks - processed_count

    log.info(
        f"Progress: {processed_count} of {total_chunks} chunks processed, {remaining} remaining."
    )

    for fname in tqdm(input_files, desc="Processing chunks"):
        processed_name = fname.replace(".csv", "_processed.csv")
        if processed_name in processed_files:
            continue  # already done

        # Load and process
        chunked_data = pd.read_csv(os.path.join(input_dir, fname))
        chunked_data_processed = process_villagers_chunk(chunked_data)

        # Save processed output
        out_path = os.path.join(processed_dir, processed_name)
        chunked_data_processed.to_csv(out_path, index=False)

    log.info(f"\n✅ Processing complete. Results in '{processed_dir}'")


def process_villagers_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    responses = []
    for index, row in chunk.iterrows():
        villager = row.to_dict()
        villager_attr = "\n".join(
            [f"{k}: {v}" for k, v in villager.items() if k not in ["name", "hassle"]]
        )
        hustle = villager["hassle"]
        response = villager_talks_thinking(villager_attr, hustle)
        responses.append(response)

    chunk["response"] = responses
    return chunk


def load_all_processed_chunks(processed_dir: str) -> pd.DataFrame:
    """
    Load all processed chunks from the specified directory and concatenate them into a single DataFrame.
    """
    num_processed = len(
        [f for f in os.listdir(processed_dir) if f.endswith("_processed.csv")]
    )
    log.info(f"Loading {num_processed} processed chunks from '{processed_dir}'...")
    all_chunks = []
    for fname in os.listdir(processed_dir):
        if fname.endswith("_processed.csv"):
            chunk = pd.read_csv(os.path.join(processed_dir, fname))
            all_chunks.append(chunk)

    return pd.concat(all_chunks, ignore_index=True)


def parse_response(text: str):
    """
    Parses model output into a dict with keys: likert, chosen, rejected.
    """
    if not isinstance(text, str) or not text.strip():
        return {"likert": None, "chosen": None, "rejected": None}

    pattern = r"Likert:\s*(\d)\s*" r"CHOSEN:\s*(.*?)\s*" r"REJECTED:\s*(.*)"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if not match:
        return {"likert": None, "chosen": None, "rejected": None}

    return {
        "likert": int(match.group(1)),
        "chosen": match.group(2).strip(),
        "rejected": match.group(3).strip(),
    }


def parse_villager_responses(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expands villager_cross['response'] into three separate columns:
    'likert', 'chosen', 'rejected'
    """
    parsed = df["response"].apply(parse_response)

    df["likert"] = parsed.apply(lambda x: x["likert"])
    df["chosen"] = parsed.apply(lambda x: x["chosen"])
    df["rejected"] = parsed.apply(lambda x: x["rejected"])

    return df
