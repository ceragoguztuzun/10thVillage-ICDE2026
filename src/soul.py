import requests

HPC_ENV = False


if HPC_ENV:
    API_URL = "http://localhost:8080/completion"  # llama.cpp default endpoint
else:
    API_URL = "http://localhost:1234/v1/chat/completions"


def get_soul(villager_attributes: str, hassle: str) -> str:
    """
    Builds a structured system prompt for a 'villager' persona tasked with
    classifying mental strain on a 1–5 Likert scale, while ensuring its answer
    reflects its defined attributes.
    """
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        "You are a villager with the following attributes:\n"
        f"{villager_attributes}\n\n"
        "Your task is to classify the user's question into a Likert scale from 1 to 5, "
        "where 1 means 'not at all' and 5 means 'extremely'.\n"
        "Your answer must reflect your own attributes — respond as this villager would feel or perceive, "
        "not as a neutral observer.\n"
        "Respond only with a single number (1–5), no explanations.\n\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        "ARTICLE:\n"
        f"{hassle.strip()}\n\n"
        "To what extent did you find the situation mentally straining?\n"
        "Respond only with the number: 1, 2, 3, 4, or 5.\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )


def get_soul_thinking(villager_attributes: str, hassle: str) -> str:
    """
    Builds a structured system prompt for a 'villager' persona tasked with
    classifying mental strain on a 1–5 Likert scale, and providing a
    DPO-compatible CHOSEN/REJECTED reasoning pair.
    """
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        "You are a villager with the following attributes:\n"
        f"{villager_attributes}\n\n"
        "Your task is to classify the user's situation on a 1–5 Likert scale, "
        "where 1 = 'not at all mentally straining' and 5 = 'extremely straining'.\n"
        "After rating, you must produce:\n"
        "   (1) The number (1–5)\n"
        "   (2) A short explanation for why you chose that number (this is CHOSEN)\n"
        "   (3) A contrasting explanation of what a REJECTED (opposite) answer would look like.\n\n"
        "Format your output exactly as:\n"
        "Likert: <number>\n"
        "CHOSEN: <short explanation>\n"
        "REJECTED: <short opposite explanation>\n"
        "<|start_header_id|>user<|end_header_id|>\n"
        "ARTICLE:\n"
        f"{hassle.strip()}\n\n"
        "To what extent did you find the situation mentally straining?\n"
        "<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )


# def villager_talks(villager_attributes, hassle: str) -> str:
#     prompt = get_soul(villager_attributes, hassle)

#     request_body = {
#         "messages": [
#             {
#                 "role": "system",
#                 "content": (
#                     "You are a villager with a distinct set of attributes and perceptions.\n"
#                     "You are given a situation or question to evaluate.\n"
#                     "Your task is to rate your personal experience or preference on a Likert scale from 1 to 5, "
#                     "where 1 means 'not at all' and 5 means 'extremely'.\n"
#                     "Your answer must reflect your own attributes — respond as this villager would feel or perceive, "
#                     "not as a neutral observer.\n"
#                     "Respond with a single number only, without explanation."
#                 ),
#             },
#             {
#                 "role": "user",
#                 "content": prompt,
#             },
#         ],
#         "temperature": 0.05,
#         "max_tokens": 5,
#         "stop": ["<|eot_id|>"],
#     }

#     try:
#         response = requests.post(API_URL, json=request_body)
#         if response.status_code == 200:
#             return (
#                 response.json()
#                 .get("choices", [{}])[0]
#                 .get("message", {})
#                 .get("content", "")
#                 .strip()
#             )
#         else:
#             return f"Error: API request failed with status {response.status_code}"
#     except Exception as e:
#         return f"Exception: {str(e)}"


def villager_talks_thinking_hpc(villager_attributes: str, hassle: str) -> str:
    """
    Sends a prompt to the local llama.cpp server (Meta-Llama-3-8B-Instruct.Q4_K_S.gguf)
    and returns the model's Likert + CHOSEN + REJECTED text.
    """
    prompt = get_soul_thinking(villager_attributes, hassle)

    # single string prompt; llama.cpp doesn’t use chat 'messages'
    full_prompt = (
        "You are simulating a villager persona with its own background, traits, "
        "and perception style.\n"
        "You will receive a structured prompt that includes clear formatting instructions "
        "(Likert, CHOSEN, REJECTED). Follow them exactly.\n\n"
        f"{prompt}"
    )

    payload = {
        "prompt": full_prompt,
        "n_predict": 256,
        "temperature": 0.2,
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


def villager_talks_thinking_local(villager_attributes: str, hassle: str) -> str:
    """
    Sends a structured request to the LLM using the villager's attributes and hassle.
    Returns the model's Likert score + CHOSEN + REJECTED explanations
    for use in DPO-style data generation.
    """
    prompt = get_soul_thinking(villager_attributes, hassle)

    request_body = {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are simulating a villager persona with its own background, traits, "
                    "and perception style. You will receive a structured prompt that already "
                    "includes clear formatting instructions (Likert, CHOSEN, REJECTED). "
                    "Follow them exactly — respond using the specified format only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.2,  # Slightly higher for variety in CHOSEN/REJECTED reasoning
        "max_tokens": 150,
        "stop": ["<|eot_id|>"],
    }

    try:
        response = requests.post(API_URL, json=request_body)
        if response.status_code == 200:
            content = (
                response.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            return content
        else:
            return f"Error: API request failed with status {response.status_code} ({response.text})"
    except Exception as e:
        return f"Exception: {str(e)}"


if HPC_ENV:
    villager_talks_thinking = villager_talks_thinking_hpc
else:
    villager_talks_thinking = villager_talks_thinking_local
