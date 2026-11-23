
from openai import OpenAI
import json
from dotenv import load_dotenv
load_dotenv(override=True)

def request_llm_messages(client, messages):
    response = client.chat.completions.create(
        model="gpt-5-nano",
        response_format={"type": "json_object"},
        messages = messages
    )
    return response


def request_llm(client, system_prompt, user_prompt):
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return request_llm_messages(client, messages)


def run_one(client, sample, system_prompt, user_prompt_tempelate):
    user_prompt = user_prompt_tempelate.format().format(**sample)
    response = request_llm(client, system_prompt, user_prompt)
    arguments = json.loads(response.choices[0].message.content)["arguments"]
    return {
            "id": sample["id"],
            "predicted_argument": arguments,
            "gold_argument": sample["gold_argument"],
        }

