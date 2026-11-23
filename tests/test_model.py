
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
)


def test_prepare_data_returns_four_parts():
    result = prepare_data()

    assert len(result) == 4


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test = prepare_data()

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > 0
    assert len(X_test) > 0


def test_train_model():
    X_train, X_test, y_train, y_test = prepare_data()

    model = train_model(X_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    X_train, X_test, y_train, y_test = prepare_data()

    model = train_model(X_train, y_train)

    accuracy = evaluate_model(model, X_test, y_test)

    assert 0 <= accuracy <= 1

