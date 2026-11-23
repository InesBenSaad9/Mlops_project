
"""Déploiements planifiés avec Prefect."""

from prefect import serve

from pipeline_prefect import all as all_flow, train, evaluate


if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["mlops", "full-pipeline"],
        ),
        train.to_deployment(
            name="ml-pipeline-train",
            tags=["mlops", "training"],
        ),
        evaluate.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["mlops", "evaluation"],
        ),
    )

