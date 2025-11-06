import pandas as pd
from google.cloud import bigquery
from feast import FeatureStore
from datetime import datetime, timedelta
from feature_repo.feature_repo.iris_definitions import iris_entity, iris_feature_view
import subprocess

print("--- Starting Feature Store Setup ---")

# 1. Pull data with DVC
print("Pulling data from DVC...")
subprocess.run(["dvc", "pull", "data/data.csv", "-f"])

# 2. Load and process data
print("Loading and processing data/data.csv...")
iris_df = pd.read_csv("data/data.csv")

iris_df["event_timestamp"] = pd.to_datetime(iris_df["event_timestamp"])
iris_df["created_timestamp"] = pd.to_datetime(iris_df["created_timestamp"])

# 4. Upload to BigQuery
print("Uploading data to BigQuery...")
PROJECT_ID = "warm-cycle-351713"
TABLE_ID = f"{PROJECT_ID}.iris_feast_store.iris_data_source"
client = bigquery.Client(project=PROJECT_ID)

# Define the explicit schema for BigQuery
schema = [
    bigquery.SchemaField("iris_id", "INTEGER"),
    bigquery.SchemaField("sepal_length", "FLOAT"),
    bigquery.SchemaField("sepal_width", "FLOAT"),
    bigquery.SchemaField("petal_length", "FLOAT"),
    bigquery.SchemaField("petal_width", "FLOAT"),
    bigquery.SchemaField("species", "STRING"),
    bigquery.SchemaField("event_timestamp", "TIMESTAMP"),
    bigquery.SchemaField("created_timestamp", "TIMESTAMP"),
]

job_config = bigquery.LoadJobConfig(
    schema=schema, # Pass the defined schema here
    write_disposition="WRITE_TRUNCATE",
)
job = client.load_table_from_dataframe(iris_df, TABLE_ID, job_config=job_config)
job.result()  # Wait for the job to complete
print(f"Successfully loaded {job.output_rows} rows to {TABLE_ID}.")

# 5. Apply and Materialize Feast
print("Applying and materializing feature store...")
fs = FeatureStore(repo_path="feature_repo/feature_repo")

# Run `feast apply` (using SDK)
# This registers the definitions
fs.apply([iris_entity,iris_feature_view])

# Run `feast materialize` (using SDK)
# This loads data from the offline store (BigQuery) into the online store (SQLite)
fs.materialize(end_date=datetime.utcnow(), start_date=datetime.utcnow() - timedelta(days=365))

print("--- Feature Store Setup Finished ---")