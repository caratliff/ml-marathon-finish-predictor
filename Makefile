export PYTHONPATH := src

install:
	pip install -r requirements-dev.txt

train:
	python -m marathon.train

lint:
	ruff check .

test: train
	pytest -q

run: train
	python app.py

docker:
	docker build -t marathon-predictor .
	docker run --rm -p 8080:8080 marathon-predictor

.PHONY: install train lint test run docker
