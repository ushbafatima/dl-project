# Cusp or core? Live demo app

A Streamlit app that runs the paper's trained model live: pick a real SPARC galaxy or simulate one, and the
3-seed ensemble infers its dark matter profile in a few seconds. Every plot is drawn from the model's real
posterior draws.

## Setup (once)

From the project folder, on the `feature/app` branch:

```
git fetch
git checkout feature/app
git pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[app]"
.venv\Scripts\python.exe scripts\download_sparc.py
```

The install brings PyTorch, Streamlit and Plotly. The last line downloads the 175 public SPARC rotation curves.

## Run

```
.venv\Scripts\python.exe -m streamlit run app\app.py
```

Open the `Local URL` it prints (usually http://localhost:8501). The first load takes about 15 to 20 seconds
while the 3 networks load; after that each change takes 2 to 4 seconds. Stop with Ctrl+C.

## What is where

| File | What it does | Safe to restyle? |
|---|---|---|
| `app.py` | the page: layout, sidebar, cards, text, CSS (the `css()` function) | yes, freely |
| `figures.py` | the 4 two-dimensional plots (matplotlib) | colours, sizes, labels: yes |
| `views3d.py` | the two 3D views (plotly) | colours, sizes, camera: yes; keep the sampling in `halo_points` |
| `core.py` | the engine: loads the models, runs inference, physics, fits | **no**, it is the science; ask first |
| `models/` | the 3 trained networks the paper's results come from | never edit |
| `data/` | precomputed SPARC results from the paper (MCMC, GP, Hayashi et al. 2026) | never edit |
| `../.streamlit/config.toml` | Streamlit's dark theme colours | yes |

Look and feel: dark background `#24201A`, deep purple `#3F2548`, indigo `#35369C`, lavender `#7C679E`,
cream `#C8C793`; font Space Grotesk (`assets/fonts`, embedded by `css()` in `app.py`).

## Rules that keep the demo honest

- Everything shown must come from `core.py` (the live model) or `data/` (labelled as precomputed). No made-up
  or hard-coded numbers.
- The call rule (core or cusp only at 95% probability, else undecided) is the paper's; do not change it.
- After any change, check that the app still runs without errors:

```
.venv\Scripts\python.exe -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app/app.py', default_timeout=300).run(); print('errors:', [e.value for e in at.exception] or 'none')"
```

## Git

Work on `feature/app`, pull before you start, commit small steps with short messages, push often, so two
people can work on it without conflicts.
