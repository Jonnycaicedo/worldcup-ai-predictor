# World Cup AI Predictor

![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)

ML-powered World Cup match predictor using historical data and team statistics.

## Project Structure

```
src/
  data/         - Data scraping and loading
  features/     - Feature engineering / preprocessing
  models/       - ML model training and prediction
  visualization/ - Charts and plots
  web/          - Flask web app
tests/          - Test suite
data/           - Raw and processed datasets
models/         - Trained model artifacts
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python -m src.web.app
```

## License

MIT
