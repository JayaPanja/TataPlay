
import sqlite3
import pandas as pd
from pathlib import Path

# -------------------------------------------------
# Project paths
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
SQL_DIR = BASE_DIR / "sql"

DB_FILE = DATA_DIR / "tataplay.db"
QUERY_FILE = SQL_DIR / "queries.sql"


# -------------------------------------------------
# Step 1: Load cleaned CSV files
# -------------------------------------------------

def load_clean_data():

    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    plans = pd.read_csv(CLEAN_DIR / "plans.csv")

    print("Cleaned CSV files loaded successfully")

    return subscribers, recharges, plans


# -------------------------------------------------
# Step 2: Store data in SQLite database
# -------------------------------------------------

def create_database(subscribers, recharges, plans):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_FILE) as conn:

        subscribers.to_sql(
            "subscribers",
            conn,
            if_exists="replace",
            index=False
        )

        recharges.to_sql(
            "recharges",
            conn,
            if_exists="replace",
            index=False
        )

        plans.to_sql(
            "plans",
            conn,
            if_exists="replace",
            index=False
        )

    print("\nSQLite database created:", DB_FILE)
    print("Three tables stored successfully")


# -------------------------------------------------
# Step 3: Read SQL queries from queries.sql
# -------------------------------------------------

def read_sql_queries():

    queries = []
    statement = ""

    with open(QUERY_FILE, "r", encoding="utf-8") as file:

        for line in file:

            statement += line

            if sqlite3.complete_statement(statement):
                if statement.strip():
                    queries.append(statement.strip())

                statement = ""

    if statement.strip():
        raise ValueError("Incomplete SQL statement in queries.sql")

    if len(queries) != 4:
        raise ValueError(
            f"Expected 4 SQL queries, found {len(queries)}"
        )

    return queries


# -------------------------------------------------
# Step 4: Execute SQL queries
# -------------------------------------------------

def execute_queries():

    queries = read_sql_queries()

    with sqlite3.connect(DB_FILE) as conn:

        for i, query in enumerate(queries, start=1):

            result = pd.read_sql_query(query, conn)

            print("\n" + "=" * 60)
            print(f"QUERY Q{i} RESULTS")
            print("=" * 60)

            print(result.to_string(index=False))

            if i == 1:
                validate_q1(result, conn)

            elif i == 2:
                validate_q2(result)

            elif i == 3:
                validate_q3(result)

            elif i == 4:
                validate_q4(result)


# -------------------------------------------------
# Step 5: Q1 validation using pandas groupby
# -------------------------------------------------

def validate_q1(sql_result, conn):

    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers", conn
    )

    recharges = pd.read_sql_query(
        "SELECT * FROM recharges", conn
    )

    plans = pd.read_sql_query(
        "SELECT * FROM plans", conn
    )

    successful = recharges[
        recharges["status"].astype(str).str.strip().str.lower()
        .isin(["success", "successful"])
    ]

    merged = (
        successful
        .merge(subscribers, on="subscriber_id", how="inner")
        .merge(plans, on="plan_id", how="inner")
    )

    pandas_result = (
        merged.groupby("plan_name")
        .agg(
            total_revenue=("amount_inr", "sum"),
            average_revenue=("amount_inr", "mean"),
            unique_subscribers=("subscriber_id", "nunique")
        )
        .reset_index()
    )

    pandas_result["average_revenue"] = (
        pandas_result["average_revenue"].round(2)
    )

    pandas_result = pandas_result.sort_values(
        "total_revenue", ascending=False
    )

    print("\nQ1: Pandas groupby cross-check")

    print(pandas_result.to_string(index=False))

    # Confirm Premium row against SQL result
    sql_premium = sql_result[
        sql_result["plan_name"] == "Premium"
    ].iloc[0]

    pandas_premium = pandas_result[
        pandas_result["plan_name"] == "Premium"
    ].iloc[0]

    assert int(sql_premium["total_revenue"]) == int(
        pandas_premium["total_revenue"]
    )

    assert round(sql_premium["average_revenue"], 2) == round(
        pandas_premium["average_revenue"], 2
    )

    assert int(sql_premium["unique_subscribers"]) == int(
        pandas_premium["unique_subscribers"]
    )

    print("\nQ1 pandas groupby validation passed!")


# -------------------------------------------------
# Step 6: Q2 validation
# -------------------------------------------------

def validate_q2(result):

    assert len(result) == 76, \
        "Expected 76 subscribers without successful recharges"

    zero_tenure = (result["tenure_months"] == 0).sum()

    assert zero_tenure == 68, \
        "Expected 68 subscribers with zero tenure"

    print("\nQ2 validation passed!")
    print("Never successfully recharged:", len(result))
    print("With zero tenure:", zero_tenure)

    print(
        "\nExplanation: An INNER JOIN only returns subscribers "
        "with matching recharge records. Subscribers without "
        "successful recharges have no matching rows, so all "
        "76 would be silently excluded."
    )


# -------------------------------------------------
# Step 7: Q3 validation
# -------------------------------------------------

def validate_q3(result):

    expected_rank1 = {
        "Bengaluru": 10,
        "Chennai": 10,
        "Delhi": 5,
        "Hyderabad": 5,
        "Kolkata": 2,
        "Mumbai": 6,
        "Pune": 4
    }

    actual_rank1 = (
        result[result["rank_position"] == 1]
        .groupby("city")
        .size()
        .to_dict()
    )

    print("\nQ3: Number of subscribers with RANK() = 1")
    print(actual_rank1)

    assert actual_rank1 == expected_rank1, \
        "Q3 rank 1 counts do not match reference"

    # Exactly one ROW_NUMBER() = 1 per city
    row_number_one = (
        result[result["row_number_position"] == 1]
        .groupby("city")
        .size()
    )

    assert (row_number_one == 1).all()

    # Display Kolkata's first four rows
    kolkata = result[
        result["city"] == "Kolkata"
    ].head(4)

    print("\nKolkata - First four subscribers:")
    print(kolkata.to_string(index=False))

    expected_kolkata = [
        ("TP00074", 6876, 1, 1, 1),
        ("TP00917", 6876, 1, 1, 2),
        ("TP00143", 6582, 3, 2, 3),
        ("TP01355", 6582, 3, 2, 4)
    ]

    actual_kolkata = [
        (
            row.subscriber_id,
            int(row.total),
            int(row.rank_position),
            int(row.dense_rank_position),
            int(row.row_number_position)
        )
        for row in kolkata.itertuples()
    ]

    assert actual_kolkata == expected_kolkata, \
        "Kolkata ranking does not match reference"

    print("\nQ3 validation passed!")

    print(
        "\nFor selecting the top spender per city, I would use "
        "RANK() because it preserves all subscribers tied for "
        "first place; DENSE_RANK() also preserves ties but "
        "numbers subsequent ranks differently, while "
        "ROW_NUMBER() arbitrarily selects only one subscriber."
    )


# -------------------------------------------------
# Step 8: Q4 validation
# -------------------------------------------------

def validate_q4(result):

    assert len(result) == 5, \
        "Expected 5 successful recharges for TP00010"

    final_total = result["running_total"].iloc[-1]

    assert final_total == 2490, \
        "Expected final running total of 2490"

    print("\nQ4 validation passed!")
    print("Number of successful recharges:", len(result))
    print("Final running total:", final_total)


# -------------------------------------------------
# Main execution
# -------------------------------------------------

if __name__ == "__main__":

    subscribers, recharges, plans = load_clean_data()

    create_database(subscribers, recharges, plans)

    execute_queries()

    print("\n" + "=" * 60)
    print("ALL FOUR SQL QUERIES EXECUTED SUCCESSFULLY")
    print("=" * 60)
