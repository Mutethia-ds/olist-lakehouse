# Databricks notebook source
# MAGIC %md
# MAGIC # 11 — Data Contracts & Quarantine
# MAGIC
# MAGIC **Gap being closed:** the Silver notebook (03) validates data inline with ad hoc `filter()`
# MAGIC calls, and bad records are simply dropped — there's no versioned definition of what a table
# MAGIC *should* look like, and no record of *why* a given row was excluded.
# MAGIC
# MAGIC This notebook adds:
# MAGIC 1. **Versioned data contracts** (`contracts/*.yml`) — nullability, types, allowed values,
# MAGIC    uniqueness, business rules and referential rules, as data rather than scattered code.
# MAGIC 2. A **schema-evolution check** that classifies an incoming schema change as compatible,
# MAGIC    breaking, or dangerous against the contract — instead of silently accepting any new
# MAGIC    column shape.
# MAGIC 3. A real **quarantine table** that records *why* each row failed, not just that it did.
# MAGIC
# MAGIC This runs against three tables (`orders`, `order_items`, `order_reviews`) as a demonstration
# MAGIC of the pattern — see the note at the end for how it generalizes to the rest of Bronze.
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_bronze.*` + `contracts/*.yml` → Target:
# MAGIC `workspace.olist_lakeflow_silver.quarantine_records`, `workspace.olist_lakeflow_silver.data_quality_results`

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment configuration
# MAGIC
# MAGIC The catalog is a job/notebook parameter, not a hard-coded literal, so this notebook can be
# MAGIC pointed at a dev, test, or prod catalog via `resources/pipeline.yml`'s `base_parameters`
# MAGIC without editing any code (see the project README's environment-separation notes).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
CATALOG = dbutils.widgets.get("catalog")
print("Running against catalog:", CATALOG)

# COMMAND ----------


# MAGIC %pip install pyyaml --quiet

# COMMAND ----------

import yaml
import hashlib
import json
import uuid
from datetime import datetime
from pyspark.sql import functions as F
from pyspark.sql.types import *

BRONZE = f"{CATALOG}.olist_lakeflow_bronze"
SILVER = f"{CATALOG}.olist_lakeflow_silver"

CONTRACTS_PATH = "../contracts"

PIPELINE_RUN_ID = str(uuid.uuid4())
print("Pipeline run ID:", PIPELINE_RUN_ID)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load contracts

# COMMAND ----------

import os

def load_contract(path):
    with open(path) as f:
        return yaml.safe_load(f)

contract_files = {
    "orders": f"{CONTRACTS_PATH}/orders_v1.yml",
    "order_items": f"{CONTRACTS_PATH}/order_items_v1.yml",
    "order_reviews": f"{CONTRACTS_PATH}/order_reviews_v1.yml",
}

contracts = {name: load_contract(path) for name, path in contract_files.items()}

for name, contract in contracts.items():
    print(f"{name}: version {contract['version']}, "
          f"{len(contract['columns'])} columns, "
          f"{len(contract.get('business_rules', []))} business rules")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Schema-evolution check
# MAGIC
# MAGIC Classify the Bronze table's actual schema against the contract:
# MAGIC - **Compatible** — a new nullable column Bronze has that the contract doesn't mention yet.
# MAGIC - **Breaking** — a contracted column's type has narrowed (e.g. STRING → INT).
# MAGIC - **Dangerous** — a contracted column is missing entirely from Bronze.
# MAGIC
# MAGIC Only a dangerous change stops the pipeline; a breaking change is logged as a warning
# MAGIC (the column still loads, but with `try_cast`-style safety downstream); a compatible change
# MAGIC is accepted silently.

# COMMAND ----------

SPARK_TYPE_MAP = {
    "string": StringType(),
    "int": IntegerType(),
    "double": DoubleType(),
    "timestamp": TimestampType(),
}

def classify_schema_change(table_name, contract):
    bronze_df = spark.table(f"{BRONZE}.{table_name}")
    bronze_fields = {f.name: f.dataType for f in bronze_df.schema.fields}
    contract_columns = {c["name"]: c for c in contract["columns"]}

    compatible, breaking, dangerous = [], [], []

    for col_name, col_def in contract_columns.items():
        if col_name not in bronze_fields:
            dangerous.append(f"Contracted column '{col_name}' is missing from Bronze.")
            continue

        expected_type = SPARK_TYPE_MAP.get(col_def["type"])
        actual_type = bronze_fields[col_name]
        # Bronze is read with inferSchema, so exact type matches aren't guaranteed even when the
        # data is fine (e.g. IntegerType vs LongType) — only flag a genuine narrowing as breaking.
        if expected_type and type(expected_type) != type(actual_type):
            if isinstance(actual_type, StringType) and not isinstance(expected_type, StringType):
                breaking.append(
                    f"Column '{col_name}' expected {col_def['type']} but Bronze has it as STRING "
                    f"(a narrowing cast — values that don't parse will become NULL)."
                )

    contract_col_names = set(contract_columns.keys())
    new_columns = set(bronze_fields.keys()) - contract_col_names - {"_ingested_at", "_source_file"}
    for col_name in new_columns:
        compatible.append(f"New column '{col_name}' present in Bronze, not yet in the contract.")

    return {"compatible": compatible, "breaking": breaking, "dangerous": dangerous}

# COMMAND ----------

schema_check_results = {}

for table_name, contract in contracts.items():
    print(f"\n{'=' * 70}\nSCHEMA CHECK: {table_name}\n{'=' * 70}")
    result = classify_schema_change(table_name, contract)
    schema_check_results[table_name] = result

    for change in result["compatible"]:
        print(f"  [COMPATIBLE] {change}")
    for change in result["breaking"]:
        print(f"  [BREAKING]   {change}")
    for change in result["dangerous"]:
        print(f"  [DANGEROUS]  {change}")

    if result["dangerous"]:
        raise ValueError(
            f"Dangerous schema change detected for '{table_name}' — halting before quarantine "
            f"validation runs against data that no longer matches its contract."
        )

print("\nNo dangerous schema changes detected. Proceeding to row-level validation.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Quarantine table
# MAGIC
# MAGIC Every rejected row is captured with *why* it failed, not just that it did — including the
# MAGIC full original record as JSON, so an engineer can actually investigate "why were these 438
# MAGIC records rejected?" instead of just knowing 438 records disappeared.

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.quarantine_records (
    quarantine_id STRING,
    source_table STRING,
    source_file STRING,
    record_hash STRING,
    failure_rule STRING,
    failure_reason STRING,
    quarantined_at TIMESTAMP,
    pipeline_run_id STRING,
    record_payload STRING
)
USING DELTA
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER}.data_quality_results (
    result_id STRING,
    source_table STRING,
    contract_version INT,
    check_name STRING,
    check_type STRING,
    rows_checked BIGINT,
    rows_failed BIGINT,
    pass_rate DOUBLE,
    evaluated_at TIMESTAMP,
    pipeline_run_id STRING
)
USING DELTA
""")

print("Quarantine and DQ-results tables ready.")

# COMMAND ----------

def row_hash(columns):
    """Stable hash of a record's contracted columns, used as record_hash in quarantine."""
    return F.sha2(F.concat_ws("||", *[F.coalesce(F.col(c).cast("string"), F.lit("")) for c in columns]), 256)


def quarantine_rows(df, table_name, source_file, failure_rule, failure_reason, all_columns):
    """Write the given (already-filtered-to-failures) DataFrame into the quarantine table."""
    if df.take(1) == []:
        return 0

    payload_df = df.withColumn(
        "record_payload",
        F.to_json(F.struct(*[F.col(c) for c in all_columns]))
    )

    quarantine_batch = (
        payload_df
        .withColumn("quarantine_id", F.expr("uuid()"))
        .withColumn("source_table", F.lit(table_name))
        .withColumn("source_file", F.lit(source_file))
        .withColumn("record_hash", row_hash(all_columns))
        .withColumn("failure_rule", F.lit(failure_rule))
        .withColumn("failure_reason", F.lit(failure_reason))
        .withColumn("quarantined_at", F.current_timestamp())
        .withColumn("pipeline_run_id", F.lit(PIPELINE_RUN_ID))
        .select(
            "quarantine_id", "source_table", "source_file", "record_hash",
            "failure_rule", "failure_reason", "quarantined_at", "pipeline_run_id",
            "record_payload"
        )
    )

    (
        quarantine_batch.write
        .format("delta")
        .mode("append")
        .saveAsTable(f"{SILVER}.quarantine_records")
    )

    return quarantine_batch.count()


def log_dq_result(table_name, contract_version, check_name, check_type, rows_checked, rows_failed):
    pass_rate = 1.0 if rows_checked == 0 else round(1 - (rows_failed / rows_checked), 4)

    result = spark.createDataFrame([{
        "result_id": str(uuid.uuid4()),
        "source_table": table_name,
        "contract_version": contract_version,
        "check_name": check_name,
        "check_type": check_type,
        "rows_checked": rows_checked,
        "rows_failed": rows_failed,
        "pass_rate": pass_rate,
        "evaluated_at": datetime.now(),
        "pipeline_run_id": PIPELINE_RUN_ID,
    }])

    result.write.format("delta").mode("append").saveAsTable(f"{SILVER}.data_quality_results")

    status = "PASS" if rows_failed == 0 else "FAIL"
    print(f"  [{status}] {check_name}: {rows_failed}/{rows_checked} rows failed "
          f"(pass rate {pass_rate * 100:.2f}%)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Row-level validation engine
# MAGIC
# MAGIC Row-level (nullability, allowed values, min/max), table-level (uniqueness) and cross-table
# MAGIC (referential integrity) checks, run generically from the contract definition rather than
# MAGIC hand-written per table.

# COMMAND ----------

def validate_contract(table_name, contract):
    print(f"\n{'=' * 70}\nVALIDATING: {table_name} (contract v{contract['version']})\n{'=' * 70}")

    df = spark.table(f"{BRONZE}.{table_name}")
    all_columns = [c["name"] for c in contract["columns"]]
    source_file = contract.get("source_file", table_name)

    total_rows = df.count()
    already_failed_ids = set()  # avoid double-quarantining the same row under multiple rules
    valid_df = df

    # --- Row-level: nullability ---
    for col_def in contract["columns"]:
        if not col_def.get("nullable", True):
            col_name = col_def["name"]
            failures = valid_df.filter(F.col(col_name).isNull())
            n_failed = failures.count()
            if n_failed > 0:
                quarantine_rows(
                    failures, table_name, source_file,
                    failure_rule=f"not_null:{col_name}",
                    failure_reason=f"Required column '{col_name}' was NULL.",
                    all_columns=all_columns,
                )
            log_dq_result(table_name, contract["version"], f"not_null:{col_name}", "row_level",
                          total_rows, n_failed)
            valid_df = valid_df.filter(F.col(col_name).isNotNull())

    # --- Row-level: allowed values ---
    for col_def in contract["columns"]:
        if "allowed_values" in col_def:
            col_name = col_def["name"]
            allowed = col_def["allowed_values"]
            failures = valid_df.filter(~F.col(col_name).isin(allowed) & F.col(col_name).isNotNull())
            n_failed = failures.count()
            if n_failed > 0:
                quarantine_rows(
                    failures, table_name, source_file,
                    failure_rule=f"allowed_values:{col_name}",
                    failure_reason=f"Column '{col_name}' had a value outside {allowed}.",
                    all_columns=all_columns,
                )
            log_dq_result(table_name, contract["version"], f"allowed_values:{col_name}", "row_level",
                          total_rows, n_failed)
            valid_df = valid_df.filter(F.col(col_name).isin(allowed) | F.col(col_name).isNull())

    # --- Row-level: min/max ---
    for col_def in contract["columns"]:
        col_name = col_def["name"]
        if "min_value" in col_def or "max_value" in col_def:
            condition = F.lit(True)
            if "min_value" in col_def:
                condition = condition & (F.col(col_name) >= col_def["min_value"])
            if "max_value" in col_def:
                condition = condition & (F.col(col_name) <= col_def["max_value"])
            failures = valid_df.filter(~condition & F.col(col_name).isNotNull())
            n_failed = failures.count()
            if n_failed > 0:
                quarantine_rows(
                    failures, table_name, source_file,
                    failure_rule=f"range:{col_name}",
                    failure_reason=f"Column '{col_name}' was outside the contracted range.",
                    all_columns=all_columns,
                )
            log_dq_result(table_name, contract["version"], f"range:{col_name}", "row_level",
                          total_rows, n_failed)
            valid_df = valid_df.filter(condition | F.col(col_name).isNull())

    # --- Table-level: uniqueness ---
    unique_cols = None
    if any(c.get("unique") for c in contract["columns"]):
        unique_cols = [c["name"] for c in contract["columns"] if c.get("unique")]
    elif "composite_unique_key" in contract:
        unique_cols = contract["composite_unique_key"]

    if unique_cols:
        dup_keys = (
            valid_df.groupBy(*unique_cols).count().filter(F.col("count") > 1).select(*unique_cols)
        )
        n_dup_groups = dup_keys.count()
        duplicate_rows = valid_df.join(dup_keys, on=unique_cols, how="inner")
        n_dup_rows = duplicate_rows.count()
        if n_dup_rows > 0:
            # Keep the first occurrence, quarantine the rest
            from pyspark.sql.window import Window
            w = Window.partitionBy(*unique_cols).orderBy(F.lit(1))
            ranked = valid_df.withColumn("_dup_rank", F.row_number().over(w))
            excess_duplicates = ranked.filter(F.col("_dup_rank") > 1).drop("_dup_rank")
            quarantine_rows(
                excess_duplicates, table_name, source_file,
                failure_rule=f"uniqueness:{'+'.join(unique_cols)}",
                failure_reason=f"Duplicate key on {unique_cols} — kept first occurrence only.",
                all_columns=all_columns,
            )
            valid_df = ranked.filter(F.col("_dup_rank") == 1).drop("_dup_rank")
        log_dq_result(table_name, contract["version"], f"uniqueness:{'+'.join(unique_cols)}",
                      "table_level", total_rows, n_dup_rows)

    # --- Business rules ---
    for rule in contract.get("business_rules", []):
        if rule.get("type") == "referential":
            ref_table = spark.table(f"{BRONZE}.{rule['references_table']}").select(
                F.col(rule["references_column"]).alias("_ref_key")
            ).distinct()
            failures = valid_df.join(
                ref_table, valid_df[rule["local_column"]] == ref_table["_ref_key"], "left_anti"
            )
            n_failed = failures.count()
            if n_failed > 0:
                quarantine_rows(
                    failures, table_name, source_file,
                    failure_rule=f"referential:{rule['name']}",
                    failure_reason=rule["description"],
                    all_columns=all_columns,
                )
            log_dq_result(table_name, contract["version"], rule["name"], "referential",
                          total_rows, n_failed)
            valid_df = valid_df.join(
                ref_table, valid_df[rule["local_column"]] == ref_table["_ref_key"], "left_semi"
            )
        else:
            failures = valid_df.filter(f"NOT ({rule['expression']})")
            n_failed = failures.count()
            if n_failed > 0:
                quarantine_rows(
                    failures, table_name, source_file,
                    failure_rule=f"business_rule:{rule['name']}",
                    failure_reason=rule["description"],
                    all_columns=all_columns,
                )
            log_dq_result(table_name, contract["version"], rule["name"], "business_rule",
                          total_rows, n_failed)
            valid_df = valid_df.filter(rule["expression"])

    valid_rows = valid_df.count()
    print(f"\n{table_name}: {total_rows} rows in -> {valid_rows} passed contract "
          f"({total_rows - valid_rows} quarantined)")

    return valid_df

# COMMAND ----------

validated_tables = {}

for table_name, contract in contracts.items():
    validated_tables[table_name] = validate_contract(table_name, contract)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Review the quarantine

# COMMAND ----------

print("Quarantine summary by table and rule:")
spark.sql(f"""
    SELECT source_table, failure_rule, COUNT(*) AS quarantined_records
    FROM {SILVER}.quarantine_records
    WHERE pipeline_run_id = '{PIPELINE_RUN_ID}'
    GROUP BY source_table, failure_rule
    ORDER BY source_table, quarantined_records DESC
""").show(50, truncate=False)

print("\nExample quarantined records (with the original payload for investigation):")
spark.sql(f"""
    SELECT source_table, failure_rule, failure_reason, record_payload
    FROM {SILVER}.quarantine_records
    WHERE pipeline_run_id = '{PIPELINE_RUN_ID}'
    LIMIT 5
""").show(truncate=False)

print("\nData quality pass rates this run:")
spark.sql(f"""
    SELECT source_table, check_name, check_type, rows_checked, rows_failed, pass_rate
    FROM {SILVER}.data_quality_results
    WHERE pipeline_run_id = '{PIPELINE_RUN_ID}'
    ORDER BY pass_rate ASC
""").show(50, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Note on generalizing this to the rest of Bronze
# MAGIC
# MAGIC This notebook validates three tables to demonstrate the pattern end to end without
# MAGIC duplicating it nine times. `validate_contract()` is fully generic — it reads whatever
# MAGIC `contracts/*.yml` file it's given — so extending coverage to `customers`, `products`,
# MAGIC `sellers`, `order_payments`, `geolocation` and `category_translation` is: write the
# MAGIC contract YAML, add it to `contract_files` in section 1, and re-run. No new Python logic
# MAGIC is needed. That extraction (`validate_contract` moving from this notebook into
# MAGIC `src/pipelines/bronze/contract_validator.py`) is a natural next step once all nine
# MAGIC contracts exist — see the project README's scaffolding notes.
