
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model_pipeline import load_model
from sklearn.datasets import load_iris

app = FastAPI(title="Iris Prediction API")

# Load the trained model
model = load_model()

# Get Iris class names
class_names = load_iris().target_names


# Input data structure
class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


# Prediction endpoint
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
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
