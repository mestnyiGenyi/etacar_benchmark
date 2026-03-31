import csv
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from datasets import load_dataset
from dotenv import load_dotenv
load_dotenv()


# =========================
# 1) CONFIG
# =========================

BASE_URL = os.getenv("GATEWAY_BASE_URL")
API_TOKEN = os.getenv("GATEWAY_API_TOKEN")

BASELINE_MODEL = os.getenv("BASELINE_MODEL")
WRAPPER_AGENT_ID = os.getenv("WRAPPER_AGENT_ID")

SUBJECT = os.getenv("MMLU_SUBJECT", "high_school_mathematics")
LIMIT = int(os.getenv("MMLU_LIMIT", "50"))
SPLIT = os.getenv("MMLU_SPLIT", "test")

OUTPUT_CSV = os.getenv("OUTPUT_CSV", f"mmlu_{SUBJECT}_pilot_results.csv")

TIMEOUT_SECONDS = 120
SLEEP_BETWEEN_CALLS = 0.2

CREATE_CONVERSATION_PAYLOAD: Dict[str, Any] = {}


# =========================
# 2) DATA MODELS
# =========================

@dataclass
class EvalRow:
    index: int
    subject: str
    question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    gold: str

    baseline_conversation_id: Optional[str]
    baseline_raw_text: Optional[str]
    baseline_choice: Optional[str]
    baseline_model_returned: Optional[str]
    baseline_correct: Optional[bool]
    baseline_error: Optional[str]

    wrapper_conversation_id: Optional[str]
    wrapper_raw_text: Optional[str]
    wrapper_choice: Optional[str]
    wrapper_model_returned: Optional[str]
    wrapper_correct: Optional[bool]
    wrapper_error: Optional[str]


# =========================
# 3) GATEWAY CLIENT
# =========================

class GatewayClient:
    def __init__(self, base_url: str, api_token: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "x-api-token": api_token,
            "Content-Type": "application/json",
            "Accept": "*/*",
        })

    def create_conversation(self) -> str:
        url = f"{self.base_url}/conversations"
        response = self.session.post(url, json=CREATE_CONVERSATION_PAYLOAD, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()

        conversation_id = (
            data.get("conversationId")
            or data.get("_id")
            or data.get("id")
            or (data.get("conversation") or {}).get("_id")
            or (data.get("conversation") or {}).get("id")
        )

        if not conversation_id:
            raise ValueError(f"Could not find conversation id in response: {data}")

        return conversation_id

    def send_baseline_message(self, conversation_id: str, message: str, model: str) -> Dict[str, Any]:
        url = f"{self.base_url}/conversations/{conversation_id}/messages"
        payload = {
            "message": message,
            "model": model,
            "mode": "auto",
            "tools": {
                "webSearch": False,
                "codeInterpreter": False,
                "imageGeneration": False,
            },
        }
        response = self.session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def send_wrapper_message(self, conversation_id: str, message: str, ai_super_agent_id: str) -> Dict[str, Any]:
        url = f"{self.base_url}/conversations/{conversation_id}/messages"
        payload = {
            "message": message,
            "aiSuperAgent": ai_super_agent_id,
        }
        response = self.session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()


# =========================
# 4) MMLU LOADING
# =========================

def load_mmlu_subject(subject: str, split: str, limit: int) -> List[Dict[str, Any]]:
    ds = load_dataset("cais/mmlu", subject, split=f"{split}[:{limit}]")

    rows: List[Dict[str, Any]] = []
    for i, item in enumerate(ds):
        question = item["question"]

        if "choices" in item:
            choices = item["choices"]
        else:
            choices = [item["A"], item["B"], item["C"], item["D"]]

        answer = item["answer"]
        if isinstance(answer, int):
            gold = "ABCD"[answer]
        else:
            gold = str(answer).strip().upper()

        rows.append({
            "index": i,
            "subject": subject,
            "question": question,
            "choices": choices,
            "gold": gold,
        })

    return rows


# =========================
# 5) PROMPTING
# =========================

def build_mcq_prompt(question: str, choices: List[str]) -> str:
    """
    Strict prompt: ask the model to return only one letter.
    """
    return (
        "You are answering a multiple-choice question.\n"
        "Return only one capital letter: A, B, C, or D.\n"
        "Do not explain your answer.\n\n"
        f"Question: {question}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n\n"
        "Answer:"
    )


# =========================
# 6) RESPONSE PARSING
# =========================

LETTER_RE_LIST = [
    re.compile(r"^\s*([ABCD])\s*$", re.IGNORECASE),
    re.compile(r"answer\s*[:\-]?\s*([ABCD])\b", re.IGNORECASE),
    re.compile(r"\boption\s*([ABCD])\b", re.IGNORECASE),
    re.compile(r"\(([ABCD])\)", re.IGNORECASE),
    re.compile(r"\b([ABCD])\b", re.IGNORECASE),
]

def extract_assistant_text(response_json: Dict[str, Any]) -> Optional[str]:
    assistant_message = response_json.get("assistantMessage") or {}
    content = assistant_message.get("content")
    if isinstance(content, str):
        return content.strip()
    return None

def extract_returned_model(response_json: Dict[str, Any]) -> Optional[str]:
    assistant_message = response_json.get("assistantMessage") or {}
    model = assistant_message.get("model")
    if isinstance(model, str):
        return model
    return None

def normalize_choice(raw_text: Optional[str]) -> Optional[str]:
    if not raw_text:
        return None

    text = raw_text.strip().upper()

    for pattern in LETTER_RE_LIST:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()

    return None


# =========================
# 7) SINGLE EVAL STEP
# =========================

def evaluate_one_question(
    client: GatewayClient,
    question_row: Dict[str, Any],
    baseline_model: str,
    wrapper_agent_id: str,
) -> EvalRow:
    idx = question_row["index"]
    subject = question_row["subject"]
    question = question_row["question"]
    choices = question_row["choices"]
    gold = question_row["gold"]

    prompt = build_mcq_prompt(question, choices)

    baseline_conversation_id = None
    baseline_raw_text = None
    baseline_choice = None
    baseline_model_returned = None
    baseline_correct = None
    baseline_error = None

    wrapper_conversation_id = None
    wrapper_raw_text = None
    wrapper_choice = None
    wrapper_model_returned = None
    wrapper_correct = None
    wrapper_error = None

    # Baseline 
    try:
        baseline_conversation_id = client.create_conversation()
        baseline_response = client.send_baseline_message(
            conversation_id=baseline_conversation_id,
            message=prompt,
            model=baseline_model,
        )
        baseline_raw_text = extract_assistant_text(baseline_response)
        baseline_choice = normalize_choice(baseline_raw_text)
        baseline_model_returned = extract_returned_model(baseline_response)
        baseline_correct = (baseline_choice == gold) if baseline_choice else False
    except Exception as e:
        baseline_error = str(e)

    time.sleep(SLEEP_BETWEEN_CALLS)

    # Wrapper
    try:
        wrapper_conversation_id = client.create_conversation()
        wrapper_response = client.send_wrapper_message(
            conversation_id=wrapper_conversation_id,
            message=prompt,
            ai_super_agent_id=wrapper_agent_id,
        )
        wrapper_raw_text = extract_assistant_text(wrapper_response)
        wrapper_choice = normalize_choice(wrapper_raw_text)
        wrapper_model_returned = extract_returned_model(wrapper_response)
        wrapper_correct = (wrapper_choice == gold) if wrapper_choice else False
    except Exception as e:
        wrapper_error = str(e)

    return EvalRow(
        index=idx,
        subject=subject,
        question=question,
        option_a=choices[0],
        option_b=choices[1],
        option_c=choices[2],
        option_d=choices[3],
        gold=gold,
        baseline_conversation_id=baseline_conversation_id,
        baseline_raw_text=baseline_raw_text,
        baseline_choice=baseline_choice,
        baseline_model_returned=baseline_model_returned,
        baseline_correct=baseline_correct,
        baseline_error=baseline_error,
        wrapper_conversation_id=wrapper_conversation_id,
        wrapper_raw_text=wrapper_raw_text,
        wrapper_choice=wrapper_choice,
        wrapper_model_returned=wrapper_model_returned,
        wrapper_correct=wrapper_correct,
        wrapper_error=wrapper_error,
    )


# =========================
# 8) MAIN LOOP
# =========================

def main() -> None:
    if API_TOKEN == "PUT_YOUR_TOKEN_HERE":
        raise ValueError("Please set GATEWAY_API_TOKEN before running the script.")

    print("Loading MMLU subject...")
    questions = load_mmlu_subject(SUBJECT, SPLIT, LIMIT)
    print(f"Loaded {len(questions)} questions for subject={SUBJECT}")

    client = GatewayClient(
        base_url=BASE_URL,
        api_token=API_TOKEN,
        timeout=TIMEOUT_SECONDS,
    )

    results: List[EvalRow] = []

    for row in questions:
        print(f"Processing question {row['index'] + 1}/{len(questions)}")
        result = evaluate_one_question(
            client=client,
            question_row=row,
            baseline_model=BASELINE_MODEL,
            wrapper_agent_id=WRAPPER_AGENT_ID,
        )
        results.append(result)

    df = pd.DataFrame([asdict(r) for r in results])
    df.to_csv(OUTPUT_CSV, index=False, quoting=csv.QUOTE_MINIMAL)

    html_output_full = OUTPUT_CSV.replace(".csv", "_full.html")

    html_page = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>MMLU Evaluation Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 24px;
                background: #f7f7f7;
                color: #222;
            }}
            h1, h2 {{
                margin-bottom: 8px;
            }}
            .meta {{
                margin-bottom: 20px;
                padding: 12px;
                background: white;
                border: 1px solid #ddd;
                border-radius: 8px;
            }}
            .table-wrap {{
                background: white;
                border: 1px solid #ddd;
                border-radius: 8px;
                padding: 12px;
                overflow-x: auto;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                font-size: 14px;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                vertical-align: top;
                text-align: left;
            }}
            th {{
                background: #f0f0f0;
                position: sticky;
                top: 0;
            }}
            tr:nth-child(even) {{
                background: #fafafa;
            }}
            .ok {{
                color: green;
                font-weight: bold;
            }}
            .bad {{
                color: red;
                font-weight: bold;
            }}
            .mono {{
                font-family: Consolas, monospace;
                white-space: pre-wrap;
                word-break: break-word;
            }}
        </style>
    </head>
    <body>
        <h1>MMLU Evaluation Report</h1>
        <div class="meta">
            <p><strong>Subject:</strong> {SUBJECT}</p>
            <p><strong>Questions:</strong> {len(df)}</p>
            <p><strong>Baseline model:</strong> {BASELINE_MODEL}</p>
            <p><strong>Wrapper agent id:</strong> {WRAPPER_AGENT_ID}</p>
            <p><strong>Baseline accuracy:</strong> {df['baseline_correct'].fillna(False).mean():.3f}</p>
            <p><strong>Wrapper accuracy:</strong> {df['wrapper_correct'].fillna(False).mean():.3f}</p>
        </div>

        <h2>Full Results</h2>
        <div class="table-wrap">
            {df.to_html(index=False, escape=False)}
        </div>
    </body>
    </html>
    """

    with open(html_output_full, "w", encoding="utf-8") as f:
        f.write(html_page)

    print(f"Saved full HTML report: {html_output_full}")

    baseline_answered = df["baseline_choice"].notna().sum()
    wrapper_answered = df["wrapper_choice"].notna().sum()

    baseline_accuracy = df["baseline_correct"].fillna(False).mean()
    wrapper_accuracy = df["wrapper_correct"].fillna(False).mean()

    print("\n=== SUMMARY ===")
    print(f"Subject: {SUBJECT}")
    print(f"Questions: {len(df)}")
    print(f"Baseline model: {BASELINE_MODEL}")
    print(f"Wrapper agent id: {WRAPPER_AGENT_ID}")
    print(f"Baseline parsed answers: {baseline_answered}/{len(df)}")
    print(f"Wrapper parsed answers: {wrapper_answered}/{len(df)}")
    print(f"Baseline accuracy: {baseline_accuracy:.3f}")
    print(f"Wrapper accuracy: {wrapper_accuracy:.3f}")
    print(f"Saved CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()