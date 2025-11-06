import joblib
import sys
import pandas as pd
import os
import mlflow
import mlflow.pyfunc

# New Model Loading Function
def load_model():
    """
    Loads the latest 'iris-model' from the self-hosted MLflow server.
    """
    # NOTE: This URI should be your *tracking server*, not the GCS bucket.
    # The tracking server will tell the client where the GCS artifacts are.
    MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:8081")
    print(f"Connecting to MLflow server at {MLFLOW_TRACKING_URI}...")
    
    try:
        # Set the tracking URI
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        # Model name from your training script
        model_name = "iris-lr-model" 

        # Load the latest version of the model
        model_uri = f"models:/{model_name}/latest" 

        print(f"Loading model '{model_name}' (latest) from MLflow Registry...")
        
        # --- Authentication Check for GCS ---
        # This is the standard env var MLflow/Google libraries look for.
        if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            print("\n--- WARNING ---")
            print("GOOGLE_APPLICATION_CREDENTIALS environment variable not set.")
            print("Model loading might fail if it's in GCS.")
            print("---------------")
        # ------------------------------------

        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully.")
        return model

    except Exception as e:
        print(f"Error loading model from MLflow Registry: {e}")
        print("\nCommon fixes:")
        print("  1. Is the MLFLOW_TRACKING_URI correct and the server running?")
        print("  2. Did the training script successfully register the model 'iris-lr-model'?")
        print("  3. Have you run 'pip install google-cloud-storage gcsfs'?")
        print("  4. Is GOOGLE_APPLICATION_CREDENTIALS set for GCS access?")
        return None

def format_features(features):
    """Formats a list of feature strings into a DataFrame."""
    try:
        # Convert string inputs to floats
        feature_values = [float(f) for f in features]
        
        # Create a DataFrame with the correct feature names
        # These must match what the model was trained on
        column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        if len(feature_values) != len(column_names):
             raise ValueError(f"Expected {len(column_names)} features, but got {len(feature_values)}")
             
        data_df = pd.DataFrame([feature_values], columns=column_names)
        return data_df
        
    except Exception as e:
        print(f"Error: Invalid input features. Expected 4 numbers. Got: {features}")
        print(e)
        return None

def make_prediction(model, data_df):
    """Makes a prediction using the loaded model and formatted data."""
    if model is None or data_df is None:
        return None
    
    # Make prediction
    print("Making prediction...")
    prediction = model.predict(data_df)
    return prediction[0] # Return the single prediction value

def main():
    """Main function to run the script from the command line."""
    if len(sys.argv) != 5:
        print("Usage: python predict.py <sepal_length> <sepal_width> <petal_length> <petal_width>")
        print("Example: python predict.py 5.1 3.5 1.4 0.2")
        return

    features = sys.argv[1:]
    model = load_model()
    
    if model:
        data_df = format_features(features)
        # --- This was the line with the typo ---
        if data_df is not None:
            prediction = make_prediction(model, data_df)
            if prediction is not None:
                print(f"Prediction: {prediction}")

if __name__ == "__main__":
    main()