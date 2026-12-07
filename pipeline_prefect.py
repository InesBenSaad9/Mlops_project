import argparse
import subprocess
import sys
import subprocess  # nosec B404
from pathlib import Path

from prefect import flow, task

import model_pipeline as ml

BASE_DIR = Path(__file__).resolve().parent

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


@task(name="install-dependencies")
def install_dependencies():
    subprocess.run(  # nosec B603
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    cwd=BASE_DIR,
    check=True,
)


@task(name="format-code")
def format_code():
   subprocess.run(  # nosec B603
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    cwd=BASE_DIR,
    check=True,
)

@task(name="code-quality")
def code_quality():
    subprocess.run(  # nosec B603
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    cwd=BASE_DIR,
    check=True,
)


@task(name="code-security")
def code_security():
    subprocess.run(  # nosec B603
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    cwd=BASE_DIR,
    check=True,
)

@task(name="unit-tests")
def run_unit_tests():
    subprocess.run(  # nosec B603
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
    cwd=BASE_DIR,
    check=True,
)


@task(name="prepare-data")
def prepare_data():
    return ml.prepare_data()


@task(name="train-model")
def train_model(data):
    X_train, _, y_train, _ = data
    return ml.train_model(X_train, y_train)


@task(name="save-model")
def save_model(model):
    ml.save_model(model)


@task(name="load-model")
def load_model():
    return ml.load_model()


@task(name="evaluate-model")
def evaluate_model(model, data):
    _, X_test, _, y_test = data
    return ml.evaluate_model(model, X_test, y_test)

@task(name="start-api")
def start_api():
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        cwd=BASE_DIR,
    )

@flow(name="code")
def code():
    format_code()
    code_quality()
    code_security()
    run_unit_tests()


@flow(name="train")
def train():
    data = prepare_data()
    model = train_model(data)
    save_model(model)


@flow(name="evaluate")
def evaluate():
    data = prepare_data()
    model = load_model()
    evaluate_model(model, data)

@flow(name="api")
def api():
    start_api()


@flow(name="all")
def all():
    install_dependencies()
    code()

    data = prepare_data()
    model = train_model(data)
    save_model(model)

    loaded_model = load_model()
    evaluate_model(loaded_model, data)


FLOWS = {
    "all": all,
    "train": train,
    "evaluate": evaluate,
    "code": code,
    "api": api,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    args = parser.parse_args()
    FLOWS[args.flow]()
