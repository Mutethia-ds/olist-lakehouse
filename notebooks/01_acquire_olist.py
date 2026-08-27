# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Acquire Olist Dataset
# MAGIC
# MAGIC **Purpose:** Pull the Olist Brazilian E-Commerce dataset from Kaggle and land the raw
# MAGIC CSV files in a Unity Catalog volume, ready for Bronze ingestion.
# MAGIC
# MAGIC **Catalog / schema layout used across this project (all under the `workspace` catalog):**
# MAGIC | Schema | Purpose |
# MAGIC |---|---|
# MAGIC | `workspace.olist_lakehouse` | Volume — landing zone for raw source files |
# MAGIC | `workspace.olist_lakeflow_bronze` | Bronze tables (raw + ingestion metadata) |
# MAGIC | `workspace.olist_lakeflow_silver` | Silver tables (cleaned, conformed, validated) |
# MAGIC | `workspace.olist_lakeflow_gold` | Gold tables (business-facing marts) |
# MAGIC | `workspace.olist_lakeflow_ml` | ML feature tables, predictions, model artifacts |
# MAGIC
# MAGIC This notebook only touches the volume — no bronze/silver/gold schemas are created here.

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Environment configuration
# MAGIC
# MAGIC The catalog is a job/notebook parameter, not a hard-coded literal — this notebook can be
# MAGIC pointed at a dev, test, or prod catalog via `resources/pipeline.yml`'s `base_parameters`
# MAGIC without editing any code (see the project README's environment-separation notes).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
CATALOG = dbutils.widgets.get("catalog")
print("Running against catalog:", CATALOG)

# COMMAND ----------

# MAGIC %pip install kaggle

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Kaggle authentication
# MAGIC
# MAGIC The Kaggle API token is supplied through a notebook widget rather than being hard-coded,
# MAGIC so no credential ever lives in source control.

# COMMAND ----------

import os

dbutils.widgets.text("kaggle_token", "", "Kaggle API Token")

token = dbutils.widgets.get("kaggle_token")

if not token:
    raise ValueError("Kaggle API token is required.")

os.environ["KAGGLE_API_TOKEN"] = token

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Discover source files
# MAGIC
# MAGIC Use the project's own ingestion client (`src/ingestion/kaggle`) rather than calling the
# MAGIC Kaggle SDK directly, so authentication, retries and manifesting stay reusable and testable.

# COMMAND ----------

import sys
import os

# Add the parent directory to Python path to enable src imports
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..')))

from src.ingestion.kaggle.client import KaggleClient, KaggleDataset
from src.ingestion.kaggle.manifest import build_manifest
from src.ingestion.kaggle.validator import validate_source_files


dataset = KaggleDataset(
    owner="olistbr",
    name="brazilian-ecommerce",
)

client = KaggleClient()
client.authenticate()

files = client.list_files(dataset)

print(f"Dataset: {dataset.identifier}")
print(f"Files discovered: {len(files)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Validate the file set
# MAGIC
# MAGIC Fail fast if Kaggle's file listing doesn't match what the rest of the pipeline expects —
# MAGIC this is the acquisition-layer version of a data contract check.

# COMMAND ----------

validation = validate_source_files(files)

print("Valid:", validation.valid)
print("Missing:", validation.missing_files)
print("Unexpected:", validation.unexpected_files)

if not validation.valid:
    raise ValueError(
        "Source dataset validation failed."
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Build an acquisition manifest
# MAGIC
# MAGIC The manifest records exactly what was seen at acquisition time (file names, sizes,
# MAGIC acquisition timestamp) so a later ingestion run can be compared back against it.

# COMMAND ----------

manifest = build_manifest(
    dataset.identifier,
    files,
)

print("Dataset:", manifest.dataset_id)
print("Acquired:", manifest.acquired_at)
print("File count:", manifest.file_count)

for file in manifest.files:
    print(
        f"{file.name}: "
        f"{file.size_bytes:,} bytes"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Confirm workspace catalog access

# COMMAND ----------

spark.sql("SHOW CATALOGS").show(truncate=False)
spark.sql("SHOW SCHEMAS IN workspace").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Prepare the landing volume

# COMMAND ----------

spark.sql(f"""
SHOW VOLUMES IN {CATALOG}.olist_lakehouse
""").show(truncate=False)

# COMMAND ----------

landing_path = f"/Volumes/{CATALOG}/olist_lakehouse/landing/olist"

dbutils.fs.mkdirs(landing_path)

print(f"Landing path ready: {landing_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Download the dataset into the landing volume

# COMMAND ----------

# Download dataset files using the Kaggle API
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

api.dataset_download_files(
    dataset.identifier,
    path=landing_path,
    unzip=True
)

print(f"Dataset downloaded to: {landing_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Verify what landed

# COMMAND ----------

files = dbutils.fs.ls(landing_path)

print(f"Files in landing: {len(files)}")

for file in files:
    print(f"{file.name:45} {file.size:,} bytes")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Quick sanity peek at one file
# MAGIC
# MAGIC A lightweight preview only — full schema profiling and data-quality exploration happens
# MAGIC in `02_bronze_ingestion` and `03_silver_transformation`, not here.

# COMMAND ----------

orders_path = f"{landing_path}/olist_orders_dataset.csv"

orders_preview = spark.read.csv(
    orders_path,
    header=True,
    inferSchema=True
)

print(f"Rows: {orders_preview.count():,}")
print(f"Columns: {len(orders_preview.columns)}")

display(orders_preview.limit(10))
