"""Part D Task 5: retention briefs for the 15 priority subscribers.

Run from the TataPlay repository root:
    $env:CHROMA_EMBEDDING = "onnx"  # recommended if Sentence Transformers/PyTorch failed
    python src/copilot.py

Reads:
    data/tataplay.db
    outputs/retention_priority.csv
    outputs/segments.csv
    outputs/churn_model.joblib
    data/policies/*.txt

Writes:
    outputs/retention_briefs.jsonl
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from langchain_core.output_parsers import PydanticOutputParser

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm
from src.features import (
    ALL_FEATURES,
        NUMERIC_FEATURES,
    build_feature_table,
)
from src.llm_client import call_llm
from src.rag_assistant import PolicyRetriever

DB_FILE = ROOT / "data" / "tataplay.db"
PRIORITY_FILE = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_FILE = ROOT / "outputs" / "segments.csv"
MODEL_FILE = ROOT / "outputs" / "churn_model.joblib"
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "retention_briefs.jsonl"
CUTOFF_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"


class RetentionBrief(BaseModel):
    """Validated JSON response from the retention brief model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


SQL_SUBSCRIBER_FACTS = """
SELECT
    s.subscriber_id,
    s.tenure_months,
    COALESCE(SUM(CASE
        WHEN LOWER(TRIM(r.status)) IN ('failed', 'failure') THEN 1
        ELSE 0
    END), 0) AS n_failed_6m,
    COALESCE(SUM(CASE
        WHEN LOWER(TRIM(r.status)) IN ('success', 'successful') THEN 1
        ELSE 0
    END), 0) AS n_success_6m,
    CASE
        WHEN MAX(CASE
            WHEN LOWER(TRIM(r.status)) IN ('success', 'successful')
            THEN DATE(r.recharge_date)
            ELSE NULL
        END) IS NULL THEN NULL
        ELSE CAST(
            JULIANDAY(?) - JULIANDAY(MAX(CASE
                WHEN LOWER(TRIM(r.status)) IN ('success', 'successful')
                THEN DATE(r.recharge_date)
                ELSE NULL
            END)) AS INTEGER
        )
    END AS recency_days
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id
   AND DATE(r.recharge_date) BETWEEN DATE(?) AND DATE(?)
WHERE s.subscriber_id = ?
GROUP BY s.subscriber_id, s.tenure_months
"""


def require_inputs() -> None:
    for path in [DB_FILE, PRIORITY_FILE, SEGMENTS_FILE, MODEL_FILE, POLICY_DIR]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found: {path}. Complete Parts A, B and C first."
            )


def load_database_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the clean Part A tables from SQLite, not from CSV files."""
    with sqlite3.connect(DB_FILE) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for required in ("subscribers", "recharges"):
            if required not in tables:
                raise ValueError(
                    f"Table '{required}' is missing from {DB_FILE}. "
                    "Rebuild the Part A SQLite database."
                )
        subscribers = pd.read_sql_query("SELECT * FROM subscribers", connection)
        recharges = pd.read_sql_query("SELECT * FROM recharges", connection)
    # SQLite NULLs in object columns can be Python None. Convert them before
    # the shared model feature builder so the pipeline imputes missing values.
    subscribers = subscribers.replace({None: np.nan})
    recharges = recharges.replace({None: np.nan})
    return subscribers, recharges


def read_sql_facts(subscriber_id: str) -> dict:
    """Fetch tenure and six-month recharge statistics with a parameterised SQL query."""
    with sqlite3.connect(DB_FILE) as connection:
        row = connection.execute(
            SQL_SUBSCRIBER_FACTS,
            (CUTOFF_DATE, WINDOW_START, CUTOFF_DATE, subscriber_id),
        ).fetchone()
    if row is None:
        raise KeyError(f"Subscriber {subscriber_id} was not found in SQLite.")
    columns = [
        "subscriber_id", "tenure_months", "n_failed_6m", "n_success_6m", "recency_days"
    ]
    facts = dict(zip(columns, row))
    facts["tenure_months"] = int(facts["tenure_months"])
    facts["n_failed_6m"] = int(facts["n_failed_6m"] or 0)
    facts["n_success_6m"] = int(facts["n_success_6m"] or 0)
    if facts["recency_days"] is not None:
        facts["recency_days"] = int(facts["recency_days"])
    return facts


def determine_risk_band(probability: float) -> str:
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_recommended_action(
    risk_band: str, tenure_months: int, failed_recharges_6m: int
) -> str:
    """Return the action required by the assignment's policy decision rule."""
    if risk_band == "High" and failed_recharges_6m >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def make_user_message(
    subscriber_id: str,
    risk_band: str,
    tenure_months: int,
    failed_recharges_6m: int,
    segment: str,
    chunks: list,
) -> str:
    """Build the exact FACTS / POLICY CONTEXT user-message structure."""
    context_blocks = []
    for chunk in chunks:
        context_blocks.append(f"[{chunk.source}]\n{chunk.text}")
    policy_context = "\n\n".join(context_blocks)
    return (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(failed_recharges_6m)}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )


def validate_with_retry(
    subscriber_id: str,
    risk_band: str,
    user_message: str,
    parser: PydanticOutputParser,
    expected_action: str,
    max_retries: int = 2,
) -> RetentionBrief:
    """Parse Pydantic output and retry invalid/schema-inconsistent responses."""
    system_message = (
        "RETENTION BRIEF. Return one JSON object only, with no markdown or extra text. "
        "Use only the supplied POLICY CONTEXT; do not invent an offer or policy source. "
        "The subscriber_id and risk_band in the JSON must exactly match FACTS. "
        "policy_source must be the filename of the policy passage supporting the action.\n"
        + parser.get_format_instructions()
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    last_error = "No response was parsed."
    for attempt in range(max_retries + 1):
        raw_response = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            brief = parser.parse(raw_response)
            consistency_errors = []
            if brief.subscriber_id != subscriber_id:
                consistency_errors.append(
                    f"subscriber_id must be {subscriber_id!r}, not {brief.subscriber_id!r}"
                )
            if brief.risk_band != risk_band:
                consistency_errors.append(
                    f"risk_band must be {risk_band!r}, not {brief.risk_band!r}"
                )
            if brief.recommended_action != expected_action:
                consistency_errors.append(
                    "recommended_action does not follow the retention policy rule; "
                    f"expected {expected_action!r}, got {brief.recommended_action!r}"
                )
            source_path = POLICY_DIR / brief.policy_source
            if not source_path.is_file():
                consistency_errors.append(
                    f"policy_source {brief.policy_source!r} is not a real policy file"
                )
            if brief.policy_source != "retention_offers_policy.txt":
                consistency_errors.append(
                    "policy_source must be 'retention_offers_policy.txt'"
                )
            if consistency_errors:
                raise ValueError("; ".join(consistency_errors))
            return brief
        except Exception as exc:
            # Retain the failed assistant response. The retry user message starts
            # with VALIDATION ERROR as in Task 3, then repeats the original facts
            # and context because the supplied mock reads the latest user message.
            last_error = str(exc)
            if attempt >= max_retries:
                break
            messages.append({"role": "assistant", "content": raw_response})
            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {last_error}\n\n{user_message}",
            })
    raise ValueError(
        f"Could not validate retention brief for {subscriber_id} after "
        f"{max_retries} retries: {last_error}"
    )


def build_brief(
    subscriber_id: str,
    *,
    priority_row: pd.Series | None = None,
    feature_row: pd.DataFrame | None = None,
    segment_name: str | None = None,
    sql_facts: dict | None = None,
    model=None,
    retriever: PolicyRetriever | None = None,
) -> dict:
    """Build one SQL-checked, model-rescored and policy-grounded retention brief.

    Optional arguments are used by ``main`` to reuse loaded data/model/index
    across the 15 subscribers. Calling build_brief(subscriber_id) directly
    loads the required project inputs itself.
    """
    if priority_row is None or feature_row is None or segment_name is None:
        require_inputs()
        priority = pd.read_csv(PRIORITY_FILE)
        matches = priority.loc[priority["subscriber_id"].astype(str) == str(subscriber_id)]
        if len(matches) != 1:
            raise KeyError(f"Expected one priority row for {subscriber_id}; found {len(matches)}")
        priority_row = matches.iloc[0]
        segments = pd.read_csv(SEGMENTS_FILE)
        segment_matches = segments.loc[
            segments["subscriber_id"].astype(str) == str(subscriber_id), "segment_name"
        ]
        if len(segment_matches) != 1:
            raise KeyError(f"Expected one segment for {subscriber_id}; found {len(segment_matches)}")
        segment_name = str(segment_matches.iloc[0])
        subscribers, recharges = load_database_tables()
        full_features = build_feature_table(subscribers, recharges, save=False)
        rows = full_features.loc[full_features["subscriber_id"].astype(str) == str(subscriber_id)]
        if len(rows) != 1:
            raise KeyError(f"Expected one feature row for {subscriber_id}; found {len(rows)}")
        feature_row = rows[ALL_FEATURES]
        sql_facts = read_sql_facts(subscriber_id)
        model = joblib.load(MODEL_FILE)
        retriever = retriever or PolicyRetriever(size=400, overlap=60)

    assert priority_row is not None and feature_row is not None
    assert segment_name is not None and sql_facts is not None
    assert model is not None and retriever is not None

    # Confirm the SQL-derived values against the shared Part B feature builder.
    built_row = feature_row.iloc[0]
    if int(built_row["tenure_months"]) != int(sql_facts["tenure_months"]):
        raise AssertionError(f"SQL tenure does not match feature row for {subscriber_id}")
    for count_name in ("n_success_6m", "n_failed_6m"):
        if int(built_row[count_name]) != int(sql_facts[count_name]):
            raise AssertionError(
                f"SQL {count_name} does not match shared feature builder for {subscriber_id}: "
                f"SQL={sql_facts[count_name]}, feature={built_row[count_name]}"
            )
    feature_recency = built_row["recency_days"]
    sql_recency = sql_facts["recency_days"]
    if pd.isna(feature_recency) and sql_recency is not None:
        raise AssertionError(f"SQL recency mismatch for {subscriber_id}")
    if not pd.isna(feature_recency) and int(feature_recency) != int(sql_recency):
        raise AssertionError(f"SQL recency mismatch for {subscriber_id}")

    # Explicitly replace Python None values with NaN before the pipeline call.
    X = feature_row[ALL_FEATURES].replace({None: np.nan}).copy()
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    # Keep categorical missing values as NaN so the fitted most-frequent
    # imputer handles them; do not turn None into a literal category.

    rescored_probability = float(model.predict_proba(X)[0, 1])
    file_probability = float(priority_row["churn_probability"])
    assert round(rescored_probability, 4) == round(file_probability, 4), (
        f"Saved priority probability {file_probability:.8f} and re-scored probability "
        f"{rescored_probability:.8f} disagree to 4 decimals for {subscriber_id}."
    )
    risk_band = determine_risk_band(file_probability)

    tenure_months = int(sql_facts["tenure_months"])
    failed_recharges = int(sql_facts["n_failed_6m"])
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {failed_recharges} failed recharges"
    )
    chunks = retriever.retrieve(query, k=3)
    if len(chunks) != 3:
        raise ValueError(
            f"Expected 3 policy chunks for {subscriber_id}; retrieved {len(chunks)}"
        )
    user_message = make_user_message(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        segment_name,
        chunks,
    )
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    required_action = expected_recommended_action(
        risk_band, tenure_months, failed_recharges
    )
    brief = validate_with_retry(
        subscriber_id,
        risk_band,
        user_message,
        parser,
        expected_action=required_action,
        max_retries=2,
    )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": file_probability,
        "rescored_churn_probability": rescored_probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "n_success_6m": int(sql_facts["n_success_6m"]),
        "recency_days": sql_facts["recency_days"],
        "segment": segment_name,
    }
    return {"facts": facts, "brief": brief.model_dump()}


def main() -> None:
    require_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    priority = pd.read_csv(PRIORITY_FILE)
    segments = pd.read_csv(SEGMENTS_FILE)
    if len(priority) != 15:
        raise ValueError(f"Expected 15 priority subscribers; found {len(priority)}")
    if priority["subscriber_id"].astype(str).duplicated().any():
        raise ValueError("retention_priority.csv contains duplicate subscriber IDs")

    subscribers, recharges = load_database_tables()
    feature_table = build_feature_table(subscribers, recharges, save=False)
    model = joblib.load(MODEL_FILE)
    retriever = PolicyRetriever(size=400, overlap=60)
    segment_lookup = segments.set_index("subscriber_id")["segment_name"].to_dict()
    priority_lookup = priority.set_index("subscriber_id")
    feature_lookup = feature_table.set_index("subscriber_id")

    mock_llm.reset()
    records = []
    for subscriber_id in priority["subscriber_id"].astype(str).tolist():
        if subscriber_id not in segment_lookup:
            raise KeyError(f"No segment_name found for {subscriber_id} in segments.csv")
        if subscriber_id not in feature_lookup.index:
            raise KeyError(f"No shared feature row found for {subscriber_id}")
        sql_facts = read_sql_facts(subscriber_id)
        row = feature_lookup.loc[[subscriber_id], ALL_FEATURES]
        result = build_brief(
            subscriber_id,
            priority_row=priority_lookup.loc[subscriber_id],
            feature_row=row,
            segment_name=str(segment_lookup[subscriber_id]),
            sql_facts=sql_facts,
            model=model,
            retriever=retriever,
        )
        records.append(result)
        print(
            f"{subscriber_id}: {result['brief']['risk_band']} | "
            f"{result['brief']['recommended_action']}"
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    risk_counts = Counter(item["brief"]["risk_band"] for item in records)
    action_counts = Counter(item["brief"]["recommended_action"] for item in records)
    valid_count = len(records)
    print("\n--- RETENTION COPILOT SUMMARY ---")
    print(f"Valid, consistent briefs: {valid_count}/{len(priority)}")
    print("Risk-band counts:")
    for band in ("High", "Medium", "Low"):
        print(f"  {band}: {risk_counts.get(band, 0)}")
    print("Recommended-action counts:")
    for action, count in sorted(action_counts.items()):
        print(f"  {action}: {count}")
    print("Wrote:", OUTPUT_FILE)

    # Create a ready-to-paste README section using this run's actual counts.
    summary_file = OUTPUT_DIR / "copilot_readme_summary.md"
    risk_lines = "\n".join(
        f"| {band} | {risk_counts.get(band, 0)} |"
        for band in ("High", "Medium", "Low")
    )
    action_lines = "\n".join(
        f"| {action} | {count} |"
        for action, count in sorted(action_counts.items())
    )
    summary_markdown = (
        "### Retention Copilot\n\n"
        f"**Valid and consistent briefs:** {valid_count}/{len(priority)}\n\n"
        "**Risk-band counts**\n\n"
        "| Risk band | Subscribers |\n|---|---:|\n"
        f"{risk_lines}\n\n"
        "**Recommended-action counts**\n\n"
        "| Recommended action | Subscribers |\n|---|---:|\n"
        f"{action_lines}\n\n"
        "**Policy rule verified from `retention_offers_policy.txt`**\n\n"
        "| Subscriber condition | Retention action |\n|---|---|\n"
        "| High risk and at least 3 failed recharges in the last six months | Auto-renew setup call and 7-day grace extension (instead of a discount) |\n"
        "| Otherwise High risk and tenure of at least 12 months | 15% loyalty discount on the next three recharges |\n"
        "| Otherwise High risk | Free add-on pack for 2 months |\n"
        "| Medium or Low risk | No retention offer applies |\n\n"
        "All generated briefs were checked against the subscriber ID and risk band sent to the model. "
        "The policy source was checked to be a real file and required to equal `retention_offers_policy.txt`.\n\n"
        "### Limitations and Next Steps\n\n"
        "- The subscriber and transaction data is synthetic, so results do not establish real-world retention performance.\n"
        "- Recharge behaviour is summarised over one fixed six-month observation window ending 31 March 2026; seasonality and longer-term changes are not modelled.\n"
        "- The offline `mock_llm.py` is deterministic and rule-driven; its outputs do not demonstrate the reliability, reasoning or variability of a production language model.\n"
        "- The 15-subscriber priority list comes from the Part B test set, whose churn outcomes are already known, so it is illustrative rather than a forward-looking evaluation.\n"
        "- The policy retrieval threshold has a narrow margin between the closest answerable and unanswerable questions; a different embedding runtime or model build could change borderline retrievals.\n"
        "- The retention rules are simplified and do not include every operational eligibility check, such as whether an offer was accepted in the previous 180 days or whether a closure request exists. A production workflow should check these conditions before presenting an offer.\n\n"
        "**Next steps:** Validate the model on a genuinely future cohort, add offer-history and closure-request eligibility checks, monitor retrieval quality on reviewed policy questions, and evaluate a secured production language-model endpoint with human approval before offers are sent.\n"
    )
    summary_file.write_text(summary_markdown, encoding="utf-8")
    print("README section written to:", summary_file)


if __name__ == "__main__":
    main()
