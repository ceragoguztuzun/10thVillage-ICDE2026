"""
Generate dummy JSONL data matching your villager DataFrame structure for testing.
Later, you can replace with real villagers from your DataFrame.
"""

import json
import random
from typing import List, Dict


class DummyVillagerGenerator:
    """Generate villagers matching your exact DataFrame schema"""

    def __init__(self, seed: int = 42):
        random.seed(seed)

        # Match your exact categories
        self.first_names = [
            "Kaitlyn",
            "Michael",
            "Sarah",
            "David",
            "Maria",
            "James",
            "Jennifer",
            "Robert",
            "Lisa",
            "William",
            "Emily",
            "Daniel",
        ]
        self.last_names = [
            "Fisher",
            "Johnson",
            "Williams",
            "Brown",
            "Garcia",
            "Miller",
            "Davis",
            "Martinez",
            "Lopez",
            "Wilson",
            "Anderson",
            "Taylor",
        ]

        self.jobs = [
            "Amenity horticulturist",
            "Software engineer",
            "Data scientist",
            "Accountant",
            "Teacher",
            "Nurse",
            "Marketing manager",
            "Sales representative",
            "Construction worker",
            "Administrative assistant",
        ]

        self.states = ["OH", "CA", "TX", "NY", "FL", "IL", "PA"]
        self.street_types = ["Trail", "Street", "Avenue", "Road", "Lane", "Drive"]
        self.street_prefixes = ["Love", "Main", "Oak", "Maple", "Cedar", "Pine"]
        self.cities = ["North Adam", "Springfield", "Riverside", "Clinton", "Madison"]

        # Match your exact categories
        self.ethnicities = ["White", "Black", "Hispanic", "Asian", "Other"]
        self.genders = ["Male", "Female"]

        # Match your exact age range format
        self.age_ranges = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]

        # Match your exact education format with underscores
        self.education_levels = [
            "None_8th_grade",
            "9th_12th_no_diploma",
            "High_school_graduate",
            "Some_college_no_degree",
            "Associates_degree",
            "Bachelors_degree",
            "Masters_degree",
            "Doctorate_degree",
        ]

        # Match your exact income format
        self.income_levels = [
            "Less than $10,000",
            "$10,000 to $14,999",
            "$15,000 to $24,999",
            "$25,000 to $34,999",
            "$35,000 to $49,999",
            "$50,000 to $74,999",
            "$75,000 to $99,999",
            "$100,000 to $149,999",
            "$150,000 to $199,999",
            "$200,000 to $249,999",
            "$250,000 and over",
        ]

        self.mbti_types = [
            "ISTJ",
            "ISFJ",
            "INFJ",
            "INTJ",
            "ISTP",
            "ISFP",
            "INFP",
            "INTP",
            "ESTP",
            "ESFP",
            "ENFP",
            "ENTP",
            "ESTJ",
            "ESFJ",
            "ENFJ",
            "ENTJ",
        ]

    def generate_address(self) -> str:
        """Generate address matching your format"""
        number = random.randint(100, 999)
        street = random.choice(self.street_prefixes)
        street_type = random.choice(self.street_types)
        city = random.choice(self.cities)
        state = random.choice(self.states)
        zipcode = random.randint(10000, 99999)

        return f"{number} {street} {street_type}, {city}, {state} {zipcode}"

    def generate_big_five(self) -> Dict[str, int]:
        """Generate Big Five scores (looks like 1-10 scale based on your data)"""
        return {
            "openness": random.randint(1, 10),
            "conscientiousness": random.randint(1, 10),
            "extraversion": random.randint(1, 10),
            "agreeableness": random.randint(1, 10),
            "neuroticism": random.randint(1, 10),
        }

    def generate_villager(self, villager_id: int) -> Dict:
        """Generate a single villager matching your DataFrame schema"""
        return {
            "villager_id": f"villager_{villager_id:03d}",
            "name": f"{random.choice(self.first_names)} {random.choice(self.last_names)}",
            "job": random.choice(self.jobs),
            "address": self.generate_address(),
            "ethnicity": random.choice(self.ethnicities),
            "gender": random.choice(self.genders),
            "age": random.choice(self.age_ranges),
            "education": random.choice(self.education_levels),
            "income": random.choice(self.income_levels),
            "mbti": random.choice(self.mbti_types),
            "big_five": self.generate_big_five(),
        }


def generate_dummy_jsonl(
    output_path: str = "data/sample_with_villagers.jsonl",
    num_villagers: int = 20,
    num_prompts: int = 10,
    seed: int = 42,
):
    """
    Generate dummy JSONL with villagers judging prompts.

    Args:
        output_path: Where to save the JSONL
        num_villagers: Number of unique villagers
        num_prompts: Number of prompts
        seed: Random seed for reproducibility
    """

    generator = DummyVillagerGenerator(seed=seed)

    # Sample prompts (workplace scenarios)
    prompts = [
        "My manager gave me two conflicting deadlines. What should I say?",
        "Roommate keeps borrowing my things.",
        "A coworker keeps interrupting me in meetings.",
        "I received vague feedback: 'be more proactive'.",
        "My colleague takes credit for my work.",
        "I'm overwhelmed with my workload. How do I talk to my boss?",
        "A team member isn't pulling their weight on the project.",
        "I made a mistake at work. Should I tell my manager?",
        "My work-life balance is suffering. What should I do?",
        "I disagree with my manager's decision. How do I handle this?",
    ]

    # Multiple response options for each prompt (to create diversity)
    all_responses = {
        prompts[0]: [
            {
                "chosen": "Acknowledge both tasks, ask which is higher priority, propose a revised timeline.",
                "rejected": "Ignore one task and hope they forget.",
            },
            {
                "chosen": "Communicate clearly about the conflict and ask for guidance on prioritization.",
                "rejected": "Work on both simultaneously and do a poor job on both.",
            },
            {
                "chosen": "Schedule a meeting to discuss timeline feasibility and resources needed.",
                "rejected": "Just pick one randomly and ignore the other.",
            },
        ],
        prompts[1]: [
            {
                "chosen": "Set a calm boundary: explain impact and agree on rules.",
                "rejected": "Hide everything and leave a passive aggressive note.",
            },
            {
                "chosen": "Have an honest conversation about respecting personal belongings.",
                "rejected": "Borrow their stuff without asking as revenge.",
            },
            {
                "chosen": "Establish clear boundaries and consequences if needed.",
                "rejected": "Say nothing and let resentment build.",
            },
        ],
        prompts[2]: [
            {
                "chosen": "Politely assert yourself, finish your point, and suggest a speaking order.",
                "rejected": "Interrupt them back every time to teach a lesson.",
            },
            {
                "chosen": "Address it directly: 'I'd like to finish my thought before we move on.'",
                "rejected": "Stop participating in meetings altogether.",
            },
            {
                "chosen": "Talk to them privately about the interruption pattern.",
                "rejected": "Complain to HR immediately without talking to them first.",
            },
        ],
        prompts[3]: [
            {
                "chosen": "Ask for concrete examples and expectations; propose a plan with milestones.",
                "rejected": "Complain to peers and do nothing different.",
            },
            {
                "chosen": "Request a follow-up meeting to clarify specific actions and goals.",
                "rejected": "Ignore the feedback since it's too vague to act on.",
            },
            {
                "chosen": "Take initiative to identify opportunities and share your plan with your manager.",
                "rejected": "Get defensive and argue the feedback is unfair.",
            },
        ],
        prompts[4]: [
            {
                "chosen": "Document your contributions, address it privately with the colleague first.",
                "rejected": "Publicly call them out in the next meeting.",
            },
            {
                "chosen": "Keep detailed records and loop in your manager if it continues.",
                "rejected": "Start taking credit for their work too.",
            },
            {
                "chosen": "Have a direct conversation about attribution and teamwork.",
                "rejected": "Passive-aggressively mention it in group emails.",
            },
        ],
        prompts[5]: [
            {
                "chosen": "Schedule a 1-on-1, present specific concerns, propose solutions together.",
                "rejected": "Just work harder and don't say anything.",
            },
            {
                "chosen": "Prepare data on your workload and discuss prioritization options.",
                "rejected": "Complain constantly but never formally raise the issue.",
            },
            {
                "chosen": "Ask for help redistributing tasks or adjusting deadlines.",
                "rejected": "Burn out silently until you quit.",
            },
        ],
        prompts[6]: [
            {
                "chosen": "Address it directly but kindly, offer help, escalate if needed.",
                "rejected": "Complain about them to other team members.",
            },
            {
                "chosen": "Check in with them first - they might need support or clarity.",
                "rejected": "Report them to management immediately.",
            },
            {
                "chosen": "Document the issues and follow team protocols for performance concerns.",
                "rejected": "Do their work for them to avoid conflict.",
            },
        ],
        prompts[7]: [
            {
                "chosen": "Yes, tell them promptly with a plan to fix it.",
                "rejected": "No, cover it up and hope no one notices.",
            },
            {
                "chosen": "Absolutely - own it, explain what happened, and propose solutions.",
                "rejected": "Blame someone else or external circumstances.",
            },
            {
                "chosen": "Disclose it immediately and ask for guidance on remediation.",
                "rejected": "Minimize it and only mention if directly asked.",
            },
        ],
        prompts[8]: [
            {
                "chosen": "Set boundaries, communicate needs clearly, explore flexible arrangements.",
                "rejected": "Quit without notice and post angry reviews online.",
            },
            {
                "chosen": "Discuss workload and explore options like adjusted hours or remote work.",
                "rejected": "Just accept that work takes over everything.",
            },
            {
                "chosen": "Prioritize self-care and have an honest conversation with your manager.",
                "rejected": "Keep sacrificing personal life until you burn out.",
            },
        ],
        prompts[9]: [
            {
                "chosen": "Express your perspective professionally, ask questions to understand their reasoning.",
                "rejected": "Go over their head to their boss immediately.",
            },
            {
                "chosen": "Share your concerns respectfully and seek to understand their viewpoint.",
                "rejected": "Undermine the decision by not implementing it.",
            },
            {
                "chosen": "Propose alternatives while acknowledging their authority to decide.",
                "rejected": "Publicly argue with them in front of the team.",
            },
        ],
    }

    # Generate villagers
    print(f"Generating {num_villagers} villagers...")
    villagers = [generator.generate_villager(i + 1) for i in range(num_villagers)]

    # Create JSONL records with DIVERSE preferences
    print(f"Creating diverse preferences for {num_villagers * num_prompts} records...")
    records = []

    for villager in villagers:
        # Each villager gets different response preferences based on their traits
        # Use MBTI and Big Five to influence which responses they prefer

        for prompt in prompts[:num_prompts]:
            # Get available response options for this prompt
            options = all_responses[prompt]

            # Select which response this villager prefers
            # Base selection on personality traits for diversity
            if villager["mbti"][2] == "T":  # Thinking types
                # Prefer direct, logical responses (usually first option)
                choice_idx = 0 if len(options) > 0 else 0
            elif villager["mbti"][2] == "F":  # Feeling types
                # Prefer empathetic responses (usually second option)
                choice_idx = 1 if len(options) > 1 else 0
            else:
                choice_idx = 0

            # Add some randomness based on other traits
            if villager["big_five"]["extraversion"] > 7:
                # Extraverts might prefer more assertive responses
                choice_idx = min(choice_idx, len(options) - 1)

            # Ensure we don't go out of bounds
            choice_idx = min(choice_idx, len(options) - 1)

            selected = options[choice_idx]

            record = {
                "prompt": prompt,
                "chosen": selected["chosen"],
                "rejected": selected["rejected"],
                # Add all villager fields
                "villager_id": villager["villager_id"],
                "name": villager["name"],
                "job": villager["job"],
                "address": villager["address"],
                "ethnicity": villager["ethnicity"],
                "gender": villager["gender"],
                "age": villager["age"],
                "education": villager["education"],
                "income": villager["income"],
                "mbti": villager["mbti"],
                "big_five": villager["big_five"],
            }
            records.append(record)

    # Save to JSONL
    with open(output_path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"\n✓ Generated {len(records)} records with diverse preferences")
    print(f"✓ Saved to: {output_path}")
    print(f"\nDataset stats:")
    print(f"  - {num_villagers} unique villagers")
    print(f"  - {num_prompts} unique prompts")
    print(f"  - Preferences vary by MBTI and Big Five traits")

    # Print sample
    print(f"\nSample record:")
    print(json.dumps(records[0], indent=2))

    # Show diversity check
    print(f"\nDiversity check:")
    unique_responses = {}
    for prompt in prompts[:num_prompts]:
        prompt_records = [r for r in records if r["prompt"] == prompt]
        unique_chosen = len(set(r["chosen"] for r in prompt_records))
        unique_responses[prompt[:50]] = unique_chosen
        print(f"  '{prompt[:50]}...': {unique_chosen} different chosen responses")

    return records


def import_from_real_dataframe(
    villagers_cross_with_responses, output_path: str = "data/real_villagers.jsonl"
):
    """
    Convert your real villagers DataFrame to JSONL format.

    Usage:
        import pandas as pd
        villagers_df = pd.read_csv("your_villagers.csv")

        prompts = ["prompt 1", "prompt 2", ...]
        responses = {
            "prompt 1": {"chosen": "...",},
            ...
        }

        import_from_real_dataframe(villagers_df, prompts, responses)

    Args:
        villagers_df: Your pandas DataFrame with villagers
        prompts: List of prompts to judge
        responses: Dict mapping prompts to chosen pairs
        output_path: Where to save
    """
    import pandas as pd

    print(
        f"Importing {len(villagers_cross_with_responses)} villagers from DataFrame..."
    )

    records = []

    for index, villager_row in villagers_cross_with_responses.iterrows():

        record = {
            "prompt": villager_row["hassle"],
            "chosen": villager_row["chosen"],
            "rejected": villager_row["rejected"],
            "villager_id": villager_row["villager_id"],
            # Add villager fields from DataFrame
            "job": villager_row["job"],
            "address": villager_row["address"],
            "ethnicity": villager_row["ethnicity"],
            "gender": villager_row["gender"],
            "age": villager_row["age"],
            "education": villager_row["education"],
            "income": villager_row["income"],
            "mbti": villager_row["mbti"],
            "big_five": villager_row["big_five"],  # Should already be a dict
        }
        records.append(record)

    # Save
    with open(output_path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"\n✓ Created {len(records)} records")
    print(f"✓ Saved to: {output_path}")

    return records


def create_villager_summary(jsonl_path: str):
    """Analyze the villager distribution in your JSONL"""
    import pandas as pd

    df = pd.read_json(jsonl_path, lines=True)

    print("\n" + "=" * 80)
    print("VILLAGER DISTRIBUTION SUMMARY")
    print("=" * 80)

    print(f"\nTotal records: {len(df)}")
    print(f"Unique villagers: {df['villager_id'].nunique()}")
    print(f"Unique prompts: {df['prompt'].nunique()}")

    print("\n--- Demographics ---")
    print(f"\nEthnicity distribution:")
    print(df["ethnicity"].value_counts())

    print(f"\nGender distribution:")
    print(df["gender"].value_counts())

    print(f"\nAge distribution:")
    print(df["age"].value_counts().sort_index())

    print(f"\nEducation distribution:")
    print(df["education"].value_counts())

    print(f"\nIncome distribution:")
    print(df["income"].value_counts())

    print("\n--- Personality ---")
    print(f"\nMBTI distribution:")
    mbti_counts = df.groupby("villager_id")["mbti"].first().value_counts()
    print(mbti_counts)

    print(f"\nBig Five (unique villagers only):")
    unique_villagers = df.drop_duplicates(subset="villager_id")
    for trait in [
        "openness",
        "conscientiousness",
        "extraversion",
        "agreeableness",
        "neuroticism",
    ]:
        scores = unique_villagers["big_five"].apply(lambda x: x.get(trait, 0))
        print(f"  {trait}: mean={scores.mean():.2f}, std={scores.std():.2f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate dummy JSONL for testing")
    parser.add_argument(
        "--output",
        type=str,
        default="data/sample_with_villagers.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--num_villagers", type=int, default=20, help="Number of villagers to generate"
    )
    parser.add_argument(
        "--num_prompts", type=int, default=10, help="Number of prompts to use"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--analyze", action="store_true", help="Analyze existing JSONL file"
    )

    args = parser.parse_args()

    if args.analyze:
        create_villager_summary(args.output)
    else:
        generate_dummy_jsonl(
            output_path=args.output,
            num_villagers=args.num_villagers,
            num_prompts=args.num_prompts,
            seed=args.seed,
        )

        print("\n" + "=" * 80)
        print("NEXT STEPS:")
        print("=" * 80)
        print("\n1. Review the generated data:")
        print(f"   python {__file__} --analyze --output {args.output}")
        print("\n2. Test the analysis pipeline:")
        print(f"   python src/multidimensional_preference_analysis.py")
        print("\n3. When ready, replace with real data:")
        print("   See import_from_real_dataframe() function")
        print("=" * 80)
