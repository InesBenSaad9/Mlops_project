
import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

import model_pipeline as ml


# =========================
# CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_NAME = "inesbensaad/ines_ben_saad_4ds_mlops:latest"
CONTAINER_NAME = "iris-api"

FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# =========================
# DEPENDENCIES
# =========================

@task(name="install-dependencies")
def install_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        cwd=BASE_DIR,
        check=True,
    )


# =========================
# CODE QUALITY TASKS
# =========================

@task(name="format-code")
def format_code():
    subprocess.run(
        [sys.executable, "-m", "black", "."],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="code-quality")
def code_quality():
    subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="code-security")
def code_security():
    subprocess.run(
        [sys.executable, "-m", "bandit", "-r", ".", "-x", "./venv,./mlruns"],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="unit-tests")
def run_unit_tests():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=BASE_DIR,
        check=True,
    )


# =========================
# MACHINE LEARNING TASKS
# =========================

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


# =========================
# FASTAPI TASK
# =========================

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


# =========================
# DOCKER TASKS
# =========================

@task(name="build-docker-image")
def build_docker_image():
    subprocess.run(
        [
            "docker",
            "build",
            "-t",
            IMAGE_NAME,
            ".",
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="push-docker-image")
def push_docker_image():
    subprocess.run(
        [
            "docker",
            "push",
            IMAGE_NAME,
        ],
        cwd=BASE_DIR,
        check=True,
    )


@task(name="run-docker-container")
def run_docker_container():
    # Remove the previous container if it exists
    subprocess.run(
        [
            "docker",
            "rm",
            "-f",
            CONTAINER_NAME,
        ],
        check=False,
        capture_output=True,
    )

    # Launch the new container
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            "8000:8000",
            IMAGE_NAME,
        ],
        cwd=BASE_DIR,
        check=True,
    )


# =========================
# EXISTING PREFECT FLOWS
# =========================

@flow(name="code")
def code():
    install_dependencies()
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
    data = prepare_data()
    model = train_model(data)
    save_model(model)

    loaded_model = load_model()
    evaluate_model(loaded_model, data)


# =========================
# DOCKER BUILD FLOW
# =========================

@flow(name="docker-build")
def docker_build():
    build_docker_image()


# =========================
# DOCKER PUBLISH FLOW
# =========================

@flow(name="docker-push")
def docker_push():
    push_docker_image()


# =========================
# CD FLOW
# =========================

@flow(name="cd-deployment")
def cd():
    run_docker_container()


# =========================
# COMPLETE DOCKER FLOW
# =========================

@flow(name="docker-deployment")
def docker_deployment():
    build_docker_image()
    push_docker_image()
    run_docker_container()


# =========================
# FLOW SELECTION
# =========================

FLOWS = {
    "all": all,
    "train": train,
    "evaluate": evaluate,
    "code": code,
    "api": api,
    "docker-build": docker_build,
    "docker-push": docker_push,
    "cd": cd,
    "docker-deployment": docker_deployment,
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

