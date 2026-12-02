[![CI](https://github.com/caratliff/ml-marathon-finish-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/caratliff/ml-marathon-finish-predictor/actions/workflows/ci.yml)

# Marathon Finish Time Predictor

A small machine-learning service that estimates a marathon finish time from the last four weeks of training, with sharper estimates if you add your halfway split or a recent race. It runs as a Flask web app and JSON API in Docker.

![Model comparison](assets/model_comparison.png)

## Results

Trained on 86 marathon finishers ([Kaggle marathon time predictions dataset](https://www.kaggle.com/datasets/girardi69/marathon-time-predictions)). Errors are mean absolute error from 20 repeats of 5-fold cross-validation.

| Setting | Inputs | Best model | Average error | Baseline to beat |
|---|---|---|---|---|
| **Before the race** | km and average pace over the last 4 weeks, cross-training | Gradient boosting (monotonic) | **10.6 min** | 18.7 min (predict the average) |
| **At the halfway mark** | the above plus the half-marathon split | Linear / ridge regression | **4.5 min** | 6.7 min (Riegel's formula) |

![Predicted vs actual](assets/predicted_vs_actual.png)

## What changed in this version

The first version of this project reported an error of about 5 minutes, but that number wasn't real:

- **It leaked the answer.** The dataset's `CATEGORY` column is a binned finish time (A = under 3 hours, B = 3:00 to 3:22, and so on), and the model used it as an input. With it, a plain linear regression scores 4.7 minutes; without it, an honest pre-race model scores about 11.
- **The app couldn't run.** It loaded a preprocessor file that was never saved, and the form's field names didn't match the model's.

This version fixes both and adds:

- Two honest settings (before the race, and at halfway), each compared with a baseline a runner could compute by hand.
- Repeated cross-validation with error bars instead of a single split.
- A gradient-boosting model with **monotonic constraints**: more training volume or faster training pace can never predict a slower finish.
- A Riegel-formula estimate from any recent race.
- A working form and a JSON API, tests, linting, and CI that builds the Docker image and smoke-tests it.
- Models trained inside the Docker image, so they always match the installed scikit-learn.

## Case study: my own marathons

I ran my Strava history through the pre-race model. Inputs are the 28 days before each race.

| Race | 4-week km | Actual | Predicted | Error |
|---|---|---|---|---|
| RDC Marathon, Oct 29 2023 | 193 | 4:02:02 | 3:13:55 | −48 min |
| City of Oaks Marathon, Nov 5 2023 | 202 | 3:48:00 | 3:13:55 | −34 min |
| Richmond Marathon, Nov 11 2023 | 267 | 3:39:43 | 3:13:55 | −26 min |
| Chicago Marathon, Oct 13 2024 | 227 | 3:27:22 | 3:13:55 | −13 min |

The model is closest on Chicago, the one race I built a full block for. It misses the 2023 races by more because I ran three marathons in 13 days, so much of the "training volume" was racing and recovery. It also can't see past about 90 km per four weeks: no one in the training data ran as much as I did, so every one of my races gets the same estimate. Berlin and NYC 2025, which I ran for fun at 5:55 and 5:19, are left out of the table because effort, not fitness, set those times.

![Volume effect](assets/volume_effect.png)

**Takeaways:** at halfway, your split is by far the best predictor. Before the race, training data explains about two-thirds of the variation in finish time, and the rest comes from things it doesn't capture: long-run history, race-day conditions and pacing.

## Limitations

- Small dataset: 86 runners from a single dataset, all of whom finished in under 4 hours. Estimates for slower or very high-mileage runners are less reliable, and the app says so when an input is out of range.
- Four weeks of training is a narrow window; a full training block would carry more signal.

## Run it

```bash
make install   # pip install -r requirements-dev.txt
make test      # trains the models, then runs pytest
make run       # http://localhost:8080
```

Or with Docker:

```bash
docker build -t marathon-predictor .
docker run --rm -p 8080:8080 marathon-predictor
```

### API

```bash
curl -X POST localhost:8080/api/predict -H 'Content-Type: application/json' -d '{
  "distance_4wk": 220, "unit": "km", "avg_pace": "5:20", "xtrain": true,
  "half_split": "1:45:00",
  "race_distance_km": 21.1, "race_time": "1:31:18"
}'
```

Only `distance_4wk` and `avg_pace` are required. The response lists one estimate per method, plus notes when inputs fall outside the training data.

## Layout

```
app.py                  Flask app and JSON API
src/marathon/model.py   data cleaning, baselines, models, cross-validation
src/marathon/train.py   evaluates models, saves them, draws the figures
data/                   Kaggle dataset and my marathons (from Strava)
assets/                 figures and case-study predictions
models/metrics.json     latest cross-validation results
tests/                  model and API tests
```
