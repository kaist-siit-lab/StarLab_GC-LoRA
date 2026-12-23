# Contributing

## Setup

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

## Pull requests

- Branch from `main` and open the pull request against `main`.
- Keep one change per pull request.
- Do not change the default training and evaluation settings (75,000 updates, replace_ratio 0.2, cfg 7.5) without discussion in an issue first.

## Tests

```bash
python -m unittest discover -s tests -v
python scripts/validate_bundle.py
```
