import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
from feast import FeatureStore
from datetime import datetime, timedelta
import subprocess

# --- 1. MLflow Setup ---
MLFLOW_TRACKING_URI = "http://136.113.199.217:8081"
EXPERIMENT_NAME = "iris-lr-pipeline"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# --- 2. Feast Setup ---
fs = FeatureStore(repo_path="feature_repo/feature_repo")

# --- 3. Get Training Data from Feast ---
print("Fetching historical features from Feast...")

# First, get your ground-truth data (your "shopping list" source)
# We pull it from DVC to make sure we have it
print("Pulling ground-truth data from DVC...")
subprocess.run(["dvc", "pull", "data/data.csv", "-f"])
ground_truth_df = pd.read_csv("data/data.csv")

# Ensure timestamp columns are proper datetime objects
ground_truth_df["event_timestamp"] = pd.to_datetime(ground_truth_df["event_timestamp"])
ground_truth_df["created_timestamp"] = pd.to_datetime(ground_truth_df["created_timestamp"])

# THIS IS THE KEY: Create the entity_df *from* your ground-truth file.
# We only need the entity key (iris_id), the timestamp, and our label.
entity_df = ground_truth_df[["iris_id","event_timestamp"]]

# Now, ask Feast to "join" this list of events with the features.
# Note: We ask for the *features* but NOT the label (species),
# because the label is already in our entity_df.
training_data = fs.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
        "iris_features:species"
    ],
).to_df()

print(training_data.head())
# Handle any potential NaNs (e.g., if an event has no features *yet*)
print(f"Original training data shape: {training_data.shape}")
training_data = training_data.dropna()
print(f"Training data shape after dropping NaNs: {training_data.shape}")

# --- 4. Model Training with Hyperparameter Tuning ---
print("Starting model training with hyperparameter tuning...")

# 'training_data' now has ALL columns:
# [event_timestamp, iris_id, species, sepal_length, sepal_width, ...]
X = training_data.drop(columns=['event_timestamp', 'iris_id', 'species'])
y = training_data['species']

# Check if we have any data left to train on
if X.empty:
    print("Error: No data left for training after processing. Check your data and entity_df.")
else:
    # --- Define Hyperparameters to Tune ---
    # As requested, we'll try two different C_values
    C_values_to_try = [0.1, 1.0] 
    
    print(f"Starting hyperparameter tuning for C values: {C_values_to_try}")

    # --- Loop Through Hyperparameters ---
    for C_value in C_values_to_try:
        print(f"\n--- Training with C={C_value} ---")
        
        # Each hyperparameter combination gets its own run
        # We add a run_name to easily identify it in the MLflow UI
        with mlflow.start_run(run_name=f"lr-model-C={C_value}"):
            
            # Log the hyperparameter
            mlflow.log_param("C", C_value)
            
            # Train the model
            model = LogisticRegression(C=C_value, max_iter=200, random_state=42)
            model.fit(X, y)
            
            # Evaluate the model
            predictions = model.predict(X)
            accuracy = accuracy_score(y, predictions)
            
            # Log the metric
            mlflow.log_metric("accuracy", accuracy)
            print(f"Model Accuracy (C={C_value}): {accuracy:.3f}")
            
            # --- 5. Log & Register Model ---
            # This will log the model as an artifact for this *specific run*
            # and create a new *version* of the registered model.
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name="iris-lr-model"
            )

print("\nTraining script finished successfully.")