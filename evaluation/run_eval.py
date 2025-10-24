# python -m evaluation.run_eval


import pandas as pd
from src.metrics import judge
from tqdm import tqdm

import os
import os.path




def process_chunks_judge(
    input_dir: str,
    processed_dir: str = "chunks_processed",
):

    os.makedirs(processed_dir, exist_ok=True)

    # Get list of input and already-processed files
    input_files = sorted(
        (f for f in os.listdir(input_dir) if f.endswith(".csv")),
        reverse=True,
    )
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

    print(
        f"Progress: {processed_count} of {total_chunks} chunks processed, {remaining} remaining."
    )

    for fname in tqdm(input_files, desc="Processing chunks"):
        processed_name = fname.replace(".csv", "_processed.csv")
        if processed_name in processed_files:
            continue  # already done

        # Load and process
        chunked_data = pd.read_csv(os.path.join(input_dir, fname), quotechar='"', escapechar='\\', engine="python")
        chunked_data_processed = process_judge_chunk(chunked_data)

        # Save processed output
        out_path = os.path.join(processed_dir, processed_name)
        chunked_data_processed.to_csv(out_path, index=False)

    print.info(f"\n✅ Processing complete. Results in '{processed_dir}'")





# DATA_PATH = "./data/final_responses_combined_data.csv"
# data = pd.read_csv(DATA_PATH)


MACHINE_TYPE = "rlhf"  # "default" or "rlhf"

def process_judge_chunk(data: pd.DataFrame):


    judge_results = []

    for index, row in tqdm(data.iterrows(), total=data.shape[0]):
        villager_id = row['villager_id']
        name = row['name']
        job = row['job']
        address = row['address']
        ethnicity = row['ethnicity']
        gender = row['gender']
        age = row['age']
        education = row['education']
        income = row['income']
        mbti = row['mbti']
        big_five = row['big_five']
        hassle = row['hassle']
        response = row['response']
        likert = row['likert']
        chosen = row['chosen']
        rejected = row['rejected']

        response_machine = row[f'response_{MACHINE_TYPE}']
        likert_machine = row[f'likert_{MACHINE_TYPE}']
        chosen_machine = row[f'chosen_{MACHINE_TYPE}']
        rejected_machine = row[f'rejected_{MACHINE_TYPE}']

        judge_result = judge(
            hassle_question=hassle,
            villager_chosen=chosen,
            machine_chosen=chosen_machine,
            villager_data={
                "villager_id": villager_id,
                "name": name,
                "job": job,
                "address": address,
                "ethnicity": ethnicity,
                "gender": gender,
                "age": age,
                "education": education,
                "income": income,
                "mbti": mbti,
                "big_five": big_five,
            }
        )

        judge_results.append(judge_result)


    data[f"Judge_{MACHINE_TYPE}_vs_villager"] = judge_results

    return data


if __name__ == "__main__":
    process_chunks_judge(
        input_dir=f"./data/final_responses_combined_data_chunks/{MACHINE_TYPE}",
        processed_dir=f"./data/final_responses_combined_data_chunks/{MACHINE_TYPE}_processed",
    )
