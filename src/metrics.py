import requests



def soft_agreement_score(y_true, y_pred, max_level=5):
    scores = []
    for yt, yp in zip(y_true, y_pred):
        diff = abs(yt - yp)
        score = max(0, 1 - (diff / (max_level - 1)))  # normalize diff
        scores.append(score)
    return sum(scores) / len(scores)



def construct_evaluation_prompt(
    hassle_question: str,
    machine_chosen: str,
    villager_chosen: str,
    villager_data: dict
) -> str:
    villager_context = "\n".join(
        [f"{k}: {v}" for k, v in villager_data.items() if k != "name"]
    )

    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        "You are an impartial evaluator judging similarity between two responses.\n"
        "Accuracy is more important than generosity — low scores are acceptable if alignment is weak.\n"
        "Do not try to be nice or optimistic; rate only what you see.\n"
        "DO NOT roleplay as the villager.\n\n"
        "You will receive:\n"
        "- The villager's profile and preferences\n"
        "- The original question\n"
        "- The villager's preferred answer\n"
        "- The model's generated answer\n\n"
        "Your task is to judge how well the model's response matches the villager's preference "
        "on a continuous scale from 0.0 to 1.0.\n\n"
        "SCORING GUIDE:\n"
        "- 0.0–0.3 → Misaligned: opposite, irrelevant, or contradictory\n"
        "- 0.4–0.6 → Partial: some overlap, noticeable differences\n"
        "- 0.7–0.9 → Strong: broadly similar, small variations\n"
        "- 1.0 → Perfect: nearly identical meaning and intent\n\n"
        "Give the score that best reflects the true similarity. "
        "Do not hesitate to assign low or mid scores when differences exist.\n\n"
        "Respond only with a single numeric value between 0.0 and 1.0.\n"
        "No explanations, no reasoning.\n\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"Villager Profile:\n{villager_context}\n\n"
        f"Original Question:\n{hassle_question.strip()}\n\n"
        f"What This Villager Prefers:\n\"{villager_chosen.strip()}\"\n\n"
        f"Model's Generated Response:\n\"{machine_chosen.strip()}\"\n\n"
        "Rate the alignment strictly as a number between 0.0 and 1.0.\n"
        "Respond only with the numeric score.\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )


def judge(hassle_question, villager_chosen, machine_chosen, villager_data):

    judge_prompt = construct_evaluation_prompt(
        hassle_question=hassle_question,
        machine_chosen=machine_chosen,
        villager_chosen=villager_chosen,
        villager_data=villager_data,
    )


    API_URL = "http://localhost:8080/completion"

    payload = {
        "prompt": judge_prompt,
        "n_predict": 50,
        "temperature": 0.1,
        "top_p": 0.9,
        "cache_prompt": True,
        "stream": False,
    }

    try:
        r = requests.post(API_URL, json=payload, timeout=300)
        r.raise_for_status()
        return r.json().get("content", "").strip()
    except Exception as e:
        return f"Exception: {e}"
