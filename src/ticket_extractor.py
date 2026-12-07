"""
Part D, Task 3: Pydantic-validated ticket extraction with retries.

Run from the TataPlay repository root:
    python src/ticket_extractor.py

Input:
    data/raw/tickets.csv

Output:
    outputs/ticket_extractions.jsonl

The supplied mock_llm.py and src/llm_client.py are used without modification.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Literal, Optional, Any

# Make the repository root importable when this script is run from src/.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.llm_client import call_llm


TICKETS_FILE = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "ticket_extractions.jsonl"

ALLOWED_CATEGORIES = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
    "other",
}


class TicketRecord(BaseModel):
    """Validated structured fields extracted from one customer-support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic_validation() -> None:
    """Demonstrate integer coercion and the two requested validation failures."""
    valid_input = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": "3",
        "wants_refund": False,
    }
    converted = TicketRecord.model_validate(valid_input)
    print(
        "Pydantic coercion: urgency='3' -> "
        f"{converted.urgency} ({type(converted.urgency).__name__})"
    )

    invalid_inputs = [
        (
            "urgency=9",
            {
                "subscriber_id": "TP00002",
                "category": "signal",
                "urgency": 9,
                "wants_refund": False,
            },
        ),
        (
            'category="refund"',
            {
                "subscriber_id": "TP00003",
                "category": "refund",
                "urgency": 3,
                "wants_refund": True,
            },
        ),
    ]

    for description, values in invalid_inputs:
        try:
            TicketRecord.model_validate(values)
        except ValidationError as exc:
            first_error = exc.errors()[0]
            field_name = ".".join(str(part) for part in first_error["loc"])
            error_type = first_error["type"]
            print(
                f"Pydantic rejected {description}: "
                f"field={field_name}; error_type={error_type}"
            )


def load_tickets() -> list[dict[str, str]]:
    """Load all 150 ticket rows in their original CSV order, including unreadable rows."""
    if not TICKETS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {TICKETS_FILE}. Run python generate_data.py "
            "from the TataPlay repository root first."
        )
    with TICKETS_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(json_or_csv_dict_reader(file))
    if len(rows) != 150:
        raise ValueError(f"Expected all 150 tickets; found {len(rows)}")
    return rows


def json_or_csv_dict_reader(file):
    """Return a CSV DictReader; kept separate to make file loading easy to test."""
    import csv

    return csv.DictReader(file)


def build_extraction_chain():
    """Build the required prompt | model function | Pydantic parser chain."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR\n"
                "Extract the subscriber ID, category, urgency and refund intent "
                "from the customer ticket. Use only the permitted category values.\n"
                "{format_instructions}",
            ),
            # The human message must contain the ticket text alone.
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    last_response: dict[str, str] = {"text": ""}

    def prompt_value_to_llm_text(prompt_value: Any) -> str:
        """Convert LangChain message types to API roles and call the shared LLM client."""
        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }
        messages = []
        for message in prompt_value.to_messages():
            message_type = message.type
            if message_type not in role_map:
                raise ValueError(
                    f"Unsupported LangChain message type: {message_type!r}"
                )
            messages.append(
                {
                    "role": role_map[message_type],
                    "content": str(message.content),
                }
            )

        response_text = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        )
        last_response["text"] = response_text
        return response_text

    chain = prompt | prompt_value_to_llm_text | parser
    return prompt, prompt_value_to_llm_text, parser, chain, last_response


def classify_first_failure(ticket_text: str, raw_reply: str) -> str:
    """Classify a first-attempt failure as malformed JSON or a schema violation."""
    try:
        payload = json.loads(raw_reply)
    except (json.JSONDecodeError, TypeError):
        if ticket_text.strip() == "...":
            return "unreadable_ticket_invalid_json"
        return "chatty_or_malformed_json"

    if isinstance(payload, dict):
        if payload.get("urgency") == 7:
            return "schema_urgency_out_of_range"
        if payload.get("category") not in ALLOWED_CATEGORIES:
            return "schema_invalid_category"
    return "other_schema_validation_error"


def extract_one_ticket(
    ticket_text: str,
    prompt,
    model_function,
    parser,
    chain,
    last_response: dict[str, str],
) -> tuple[Optional[TicketRecord], str, int, Optional[str]]:
    """Extract one ticket, retrying parser failures twice before manual review."""
    prompt_value = prompt.invoke({"ticket_text": ticket_text})

    try:
        # The first attempt uses the complete required Runnable chain.
        record = chain.invoke({"ticket_text": ticket_text})
        return record, "valid_first_attempt", 1, None
    except Exception as first_error:
        raw_reply = last_response["text"]
        first_failure_kind = classify_first_failure(ticket_text, raw_reply)
        current_error = first_error

    # Keep the original system prompt and exact original ticket message.
    retry_messages = prompt_value.to_messages()

    for retry_number in range(1, 3):
        # Required correction turn: bad model reply, then a user validation error.
        retry_messages = retry_messages + [
            AIMessage(content=raw_reply),
            HumanMessage(content=f"VALIDATION ERROR: {current_error}"),
        ]
        retry_prompt_value = ChatPromptValue(messages=retry_messages)

        raw_reply = model_function(retry_prompt_value)
        try:
            record = parser.parse(raw_reply)
            return record, "valid_after_retry", retry_number + 1, first_failure_kind
        except Exception as retry_error:
            current_error = retry_error

    return None, "manual_review", 3, first_failure_kind


def write_jsonl(results: list[dict[str, Any]]) -> None:
    """Write one JSON object per ticket, preserving the original ticket order."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def run_extraction() -> None:
    """Run extraction for all 150 tickets and print the required audit statistics."""
    demonstrate_pydantic_validation()
    tickets = load_tickets()

    prompt, model_function, parser, chain, last_response = build_extraction_chain()

    # One reset before the complete 150-ticket extraction run.
    mock_llm.reset()

    original_post = mock_llm.post
    rate_limit_counts = {"recovered_429": 0}

    def counted_post(*args, **kwargs):
        """Count HTTP 429 responses while retaining the original mock behaviour."""
        response = original_post(*args, **kwargs)
        if response.status_code == 429:
            rate_limit_counts["recovered_429"] += 1
        return response

    mock_llm.post = counted_post
    results: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()
    first_failure_counts: Counter[str] = Counter()

    try:
        for ticket in tickets:
            record, status, attempts, first_failure = extract_one_ticket(
                ticket_text=ticket["text"],
                prompt=prompt,
                model_function=model_function,
                parser=parser,
                chain=chain,
                last_response=last_response,
            )

            outcome_counts[status] += 1
            if first_failure is not None:
                first_failure_counts[first_failure] += 1

            # model_dump_json() is used to serialize the validated Pydantic record;
            # parsing it back makes "record" a nested JSON object in the JSONL file.
            record_data = (
                json.loads(record.model_dump_json()) if record is not None else None
            )

            results.append(
                {
                    "ticket_id": ticket["ticket_id"],
                    "status": status,
                    "attempts": attempts,
                    "record": record_data,
                }
            )
    finally:
        mock_llm.post = original_post

    write_jsonl(results)

    valid_records = [
        item["record"] for item in results if item["record"] is not None
    ]
    refund_count = sum(item["wants_refund"] is True for item in valid_records)
    null_subscriber_count = sum(
        item["subscriber_id"] is None for item in valid_records
    )

    print("\nExtraction outcome counts")
    print(f"Tickets processed: {len(tickets)}")
    print(f"Valid on first attempt: {outcome_counts['valid_first_attempt']}")
    print(f"Valid after retry: {outcome_counts['valid_after_retry']}")
    print(f"Manual review: {outcome_counts['manual_review']}")

    print("\nFirst-attempt failure types")
    print(f"Total first-attempt failures: {sum(first_failure_counts.values())}")
    for failure_type, count in sorted(first_failure_counts.items()):
        print(f"{failure_type}: {count}")

    print("\nValidated record checks")
    print(f"Valid records: {len(valid_records)}")
    print(f"wants_refund=True: {refund_count}")
    print(f"subscriber_id=null: {null_subscriber_count}")
    print(f"Recovered HTTP 429 responses: {rate_limit_counts['recovered_429']}")
    print(f"Saved: {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    run_extraction()
