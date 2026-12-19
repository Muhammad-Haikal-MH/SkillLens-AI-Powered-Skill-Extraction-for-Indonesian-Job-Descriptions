from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_reports_real_model_and_its_labels():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["inference_mode"] == "model"
    assert response.json()["labels"] == ["HSkill", "SSkill", "Tech"]


def test_predict_returns_text_and_correct_offsets():
    text = "Saya menguasai Python dan komunikasi tim."
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    entities = response.json()["entities"]
    assert any(entity["text"].lower() == "python" and entity["label"] == "Tech" for entity in entities)
    for entity in entities:
        assert text[entity["start"]:entity["end"]] == entity["text"]
        assert entity["label"] in {"HSkill", "SSkill", "Tech"}


def test_predict_rejects_empty_and_oversized_input():
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={"text": "x" * 10_001}).status_code == 422


def test_predict_requires_text():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_offsets_count_unicode_codepoints():
    text = "😀 Saya menggunakan Python"
    response = client.post("/predict", json={"text": text})
    python = next(entity for entity in response.json()["entities"] if entity["text"].lower() == "python")
    assert python["start"] == text.index("Python")
    assert text[python["start"]:python["end"]] == python["text"]


def test_prediction_covers_text_after_multiple_token_windows():
    prefix = "Saya sedang belajar dan mengerjakan proyek. " * 180
    text = prefix + "Saya menggunakan Python untuk analisis data."
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    later_entities = [entity for entity in response.json()["entities"] if entity["start"] >= len(prefix)]
    assert later_entities
    for entity in later_entities:
        assert text[entity["start"]:entity["end"]] == entity["text"]
