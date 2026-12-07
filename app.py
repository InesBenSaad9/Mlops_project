
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris

app = FastAPI(title="Iris Prediction API")

# Load the model from MLflow artifacts
model = mlflow.sklearn.load_model("mlflow_model")

# Get Iris class names
class_names = load_iris().target_names


class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.post("/predict")
def predict(features: IrisFeatures):
    try:
        data = [[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]]

        prediction = int(model.predict(data)[0])

        return {
            "prediction": prediction,
            "class_name": str(class_names[prediction])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

