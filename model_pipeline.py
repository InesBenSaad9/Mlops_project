
import joblib
import mlflow
import mlflow.sklearn
import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_PATH = "model.joblib"

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Iris-Classification")

# Store the training run ID so evaluation can log into the same run
ACTIVE_RUN_ID = None


def prepare_data():
    X, y = load_iris(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_model(X_train, y_train):
    global ACTIVE_RUN_ID

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    with mlflow.start_run(run_name="RandomForest-Training") as run:
        ACTIVE_RUN_ID = run.info.run_id

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)

        mlflow.sklearn.log_model(
    sk_model=model,
    artifact_path="model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)
    return model


def save_model(model):
    joblib.dump(model, MODEL_PATH)


def load_model():
    return joblib.load(MODEL_PATH)



def evaluate_model(model, X_test, y_test):
    global ACTIVE_RUN_ID

    acc = accuracy_score(y_test, model.predict(X_test))

    with open("evaluation.txt", "w") as f:
        f.write("Model: RandomForestClassifier\n")
        f.write(f"Accuracy: {acc:.3f}\n")

    if ACTIVE_RUN_ID:
        with mlflow.start_run(run_id=ACTIVE_RUN_ID):
            mlflow.log_metric("accuracy", float(acc))
            mlflow.log_artifact("evaluation.txt")
        ACTIVE_RUN_ID = None
    else:
        with mlflow.start_run(run_name="RandomForest-Evaluation"):
            mlflow.log_metric("accuracy", float(acc))
            mlflow.log_artifact("evaluation.txt")

    print(f"Accuracy : {acc:.3f}")
    return acc
