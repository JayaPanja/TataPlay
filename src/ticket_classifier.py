"""
Part D, Task 1: prompt design and few-shot ticket classification.

Run from the TataPlay repository root:
    python src/ticket_classifier.py

Required input files:
    data/raw/tickets.csv
    data/raw/few_shot_examples.csv

Required project modules:
    mock_llm.py in the repository root
    src/llm_client.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

# Make the repository root importable when this file is run from any directory.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.llm_client import call_llm


VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}
TICKETS_FILE = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_FILE = ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "ticket_classification.csv"


def prompt_value_to_messages(prompt_value: Any) -> str:
    """Convert a LangChain prompt value to the message format expected by call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = []
    for message in prompt_value.to_messages():
        message_type = getattr(message, "type", None)
        if message_type not in role_map:
            raise ValueError(f"Unsupported LangChain message type: {message_type!r}")
        messages.append(
            {"role": role_map[message_type], "content": str(message.content)}
        )
    return call_llm(messages, temperature=0.0, max_tokens=300)


def load_readable_tickets() -> list[dict[str, str]]:
    """Load tickets in file order and exclude the four unreadable '...' records."""
    if not TICKETS_FILE.exists():
        raise FileNotFoundError(f"Could not find {TICKETS_FILE}")
    with TICKETS_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return [row for row in rows if row["text"].strip() != "..."]


def load_few_shot_examples() -> list[dict[str, str]]:
    """Load the 13 labelled examples in their supplied file order."""
    if not EXAMPLES_FILE.exists():
        raise FileNotFoundError(f"Could not find {EXAMPLES_FILE}")
    with EXAMPLES_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        examples = list(csv.DictReader(file))
    if len(examples) != 13:
        raise ValueError(f"Expected 13 few-shot examples; found {len(examples)}")
    return examples


def build_strong_system_prompt() -> str:
    """Build the required zero-shot classifier system prompt."""
    return (
        "TICKET CLASSIFIER\n"
        "You are a customer-support ticket classification assistant for Tata Play.\n"
        "Classify the customer's ticket into exactly one category.\n"
        "The only allowed labels are: billing, signal, plan_change, cancellation.\n"
        "Respond with only the label and nothing else.\n"
        "Do not create, invent, or return any new labels."
    )


def build_few_shot_system_prompt(examples: list[dict[str, str]]) -> str:
    """Append examples in the exact Ticket/Label format parsed by mock_llm."""
    example_text = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for row in examples
    )
    return build_strong_system_prompt() + "\n\nExamples:\n" + example_text


def make_chain(system_prompt: str):
    """Create the required ChatPromptTemplate | function | StrOutputParser chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket}"),
        ]
    )
    return prompt | prompt_value_to_messages | StrOutputParser()


def run_prompt(chain: Any, tickets: list[dict[str, str]]) -> tuple[list[str], int]:
    """Run one classifier prompt and return predictions plus recovered 429 count."""
    mock_llm.reset()
    original_post = mock_llm.post
    counts = {"rate_limited": 0}

    def counted_post(*args, **kwargs):
        """Count rate-limited responses while preserving the mock API behaviour."""
        response = original_post(*args, **kwargs)
        if response.status_code == 429:
            counts["rate_limited"] += 1
        return response

    mock_llm.post = counted_post
    try:
        predictions = [str(chain.invoke({"ticket": row["text"]})).strip()
                       for row in tickets]
    finally:
        mock_llm.post = original_post

    return predictions, counts["rate_limited"]


def evaluate(predictions: list[str], tickets: list[dict[str, str]]) -> dict[str, float | int]:
    """Calculate valid-label count and accuracy against true_category."""
    valid_count = sum(prediction in VALID_LABELS for prediction in predictions)
    correct_count = sum(
        prediction == row["true_category"]
        for prediction, row in zip(predictions, tickets)
    )
    return {
        "valid": valid_count,
        "correct": correct_count,
        "accuracy": correct_count / len(tickets) * 100,
    }


def write_results(
    tickets: list[dict[str, str]],
    zero_shot: list[str],
    few_shot: list[str],
) -> None:
    """Write the requested ticket-level predictions to outputs/ticket_classification.csv."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["ticket_id", "true_category", "zero_shot", "few_shot"],
        )
        writer.writeheader()
        for row, zero_prediction, few_prediction in zip(tickets, zero_shot, few_shot):
            writer.writerow(
                {
                    "ticket_id": row["ticket_id"],
                    "true_category": row["true_category"],
                    "zero_shot": zero_prediction,
                    "few_shot": few_prediction,
                }
            )


def main() -> None:
    """Run weak, strong zero-shot and few-shot classification and report the results."""
    tickets = load_readable_tickets()
    examples = load_few_shot_examples()
    if len(tickets) != 146:
        raise ValueError(f"Expected 146 readable tickets; found {len(tickets)}")

    weak_chain = make_chain("TICKET CLASSIFIER. Classify the ticket.")
    zero_chain = make_chain(build_strong_system_prompt())
    few_chain = make_chain(build_few_shot_system_prompt(examples))

    # Each independent run resets the deterministic mock's request counter.
    weak_predictions, weak_429 = run_prompt(weak_chain, tickets)
    zero_predictions, zero_429 = run_prompt(zero_chain, tickets)
    few_predictions, few_429 = run_prompt(few_chain, tickets)

    print(f"Readable tickets processed: {len(tickets)}")
    for name, predictions, recovered in [
        ("Weak", weak_predictions, weak_429),
        ("Strong zero-shot", zero_predictions, zero_429),
        ("Few-shot", few_predictions, few_429),
    ]:
        result = evaluate(predictions, tickets)
        print(
            f"{name}: valid labels {result['valid']}/{len(tickets)}; "
            f"correct {result['correct']}/{len(tickets)}; "
            f"accuracy {result['accuracy']:.2f}%; "
            f"recovered rate limits {recovered}"
        )

    write_results(tickets, zero_predictions, few_predictions)
    print(f"\nSaved: {OUTPUT_FILE.relative_to(ROOT)}")

    wrong = [
        (row["ticket_id"], row["text"], row["true_category"], prediction)
        for row, prediction in zip(tickets, few_predictions)
        if prediction != row["true_category"]
    ]
    print(f"\nFew-shot misclassifications ({len(wrong)}):")
    for ticket_id, text, truth, prediction in wrong:
        print(
            f"{ticket_id}: true={truth}; predicted={prediction}; "
            f"ticket={text}"
        )


if __name__ == "__main__":
    main()
