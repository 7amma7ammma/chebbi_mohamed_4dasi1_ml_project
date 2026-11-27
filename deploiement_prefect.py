
from datetime import timedelta

from prefect import serve

from pipeline_prefect import all_flow, train_flow


if __name__ == "__main__":

    # Deploy the complete ML pipeline once every 24 hours
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        interval=timedelta(days=1),
    )

    # Deploy the training pipeline once every 24 hours
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        interval=timedelta(days=1),
    )

    # Serve both deployments
    serve(all_deployment, train_deployment)

