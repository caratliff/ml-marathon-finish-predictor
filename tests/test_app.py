import pytest

import app as webapp


@pytest.fixture
def client():
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def test_parse_time():
    assert webapp.parse_time("1:30:00") == pytest.approx(1.5)
    assert webapp.parse_time("5:30") == pytest.approx(330 / 3600)
    assert webapp.parse_time("41") == pytest.approx(41 / 60)
    with pytest.raises(ValueError):
        webapp.parse_time("abc")


def test_api_returns_all_estimates(client):
    r = client.post("/api/predict", json={"distance_4wk": 220, "avg_pace": "5:20", "unit": "km", "xtrain": True,
                                          "half_split": "1:45:00", "race_distance_km": 21.1, "race_time": "1:31:18"})
    assert r.status_code == 200
    est = r.get_json()["estimates"]
    assert [e["method"] for e in est] == ["From your training", "From your halfway split", "From a recent race"]
    assert all(2 < e["hours"] < 6 for e in est)


def test_api_rejects_bad_input(client):
    assert client.post("/api/predict", json={"avg_pace": "5:00"}).status_code == 400


def test_form_page(client):
    assert client.get("/").status_code == 200
    r = client.post("/", data={"distance_4wk": "120", "avg_pace": "8:30", "unit": "mi"})
    assert b"From your training" in r.data


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}
