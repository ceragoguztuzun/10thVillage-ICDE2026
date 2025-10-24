import os
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm
from IPython.display import display

from src.helpers.common import load_config
from src.helpers.log import get_handler

handler = get_handler()

log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)


CONFIG_PATH = Path("villagers/config.yaml")


us_cities_data = pd.read_csv(
    "./data/uscities.csv",
    usecols=["city", "state_id", "state_name"],
)


fake = Faker("en_US")


def generate_address():
    row = us_cities_data.sample(1).iloc[0]
    return f"{row['city']}, {row['state_id']}"


def sample_from_distribution(distribution: dict, n: int):
    """Weighted random sampling from a probability dictionary."""
    keys = list(distribution.keys())
    probs = np.array(list(distribution.values()), dtype=float)

    if probs.sum() < 0.95:
        raise ValueError("Probabilities must sum to 1.")

    probs = probs / probs.sum()
    return np.random.choice(keys, size=n, p=probs)


def sample_normal_traits(distribution: dict, n: int, scale: tuple):
    """Return a list of dicts, each containing integer 1–10 trait values."""
    low, high = scale
    results = []
    for _ in range(n):
        person_traits = {}
        for trait, params in distribution.items():
            mean, std = params["mean"], params["std"]
            value = np.random.normal(mean, std)
            value = np.clip(value, low, high)
            person_traits[trait] = int(round(value))
        results.append(person_traits)
    return results


def generate_name(gender):
    gender = gender.lower()
    if gender == "male":
        return fake.first_name_male() + " " + fake.last_name()
    elif gender == "female":
        return fake.first_name_female() + " " + fake.last_name()
    else:
        return fake.name()


def generate_personas(n: int, config: dict):
    personas_cfg = config["personas"]

    job = [fake.job() for _ in range(n)]
    address = [generate_address() for _ in range(n)]
    ethnicity = sample_from_distribution(personas_cfg["ethnicity_distribution"], n)
    gender = sample_from_distribution(personas_cfg["gender_distribution"], n)
    name = [generate_name(g) for g in gender]
    age = sample_from_distribution(personas_cfg["age_distribution_adult"], n)
    education = sample_from_distribution(personas_cfg["education_distribution"], n)
    income = sample_from_distribution(personas_cfg["income_distribution"], n)
    mbti = sample_from_distribution(personas_cfg["mbti_distribution"], n)
    big_five = sample_normal_traits(
        personas_cfg["big_five_distribution"], n, scale=(1, 10)
    )

    personas_data = pd.DataFrame(
        {
            "villager_id": [f"villager_{i:05d}" for i in range(1, n + 1)],
            "name": name,
            "job": job,
            "address": address,
            "ethnicity": ethnicity,
            "gender": gender,
            "age": age,
            "education": education,
            "income": income,
            "mbti": mbti,
            "big_five": big_five,  # one dict per person, e.g. {'openness': 7.2, 'agreeableness': 5.9, ...}
        }
    )
    return personas_data


def create_villagers(data_dir: str = "./data/output") -> None:
    """Generate and save villager personas based on config.yaml settings."""
    log.info("Generating villager personas...")

    output_filename = os.path.join(data_dir, "villagers.csv")
    if os.path.exists(output_filename):
        log.warning(
            f"⚠️ Output file '{output_filename}' already exists. Skipping to avoid overwriting."
        )
        return

    config = load_config(CONFIG_PATH)
    NUM_VILLAGERS = config["experiment"]["num_villagers"]

    villagers = generate_personas(NUM_VILLAGERS, config)
    display(villagers.head())

    print_breakdown(villagers["ethnicity"], "Ethnicity breakdown:")
    print_breakdown(villagers["gender"], "Gender breakdown:")
    print_breakdown(villagers["age"], "Age breakdown:")
    print_breakdown(villagers["education"], "Education breakdown:")
    print_breakdown(villagers["income"], "Income breakdown:")
    print_breakdown(villagers["mbti"], "MBTI breakdown:")
    print_breakdown(villagers["big_five"], "Big Five breakdown:")

    villagers.to_csv("./data/output/villagers.csv", index=False)

    log.info("✅ Completed: Villagers saved in './data/output/villagers.csv'")


def print_breakdown(series: pd.Series, title: str) -> None:
    """Print normalized value counts for a Series with a title."""
    print(f"\n{title}")
    print(series.value_counts(normalize=True).round(3))


if __name__ == "__main__":
    create_villagers()
