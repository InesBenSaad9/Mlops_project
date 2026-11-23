def test_project_modules_import():
    import main
    import model_pipeline

    assert main is not None
    assert model_pipeline is not None
