<div align="center">

# 🌧️ FloodWatch Agent

**Urban flood-risk prediction from radar and forecast rainfall, with an LLM agent that explains it.**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-2C7BB6)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)](https://xgboost.ai/)
[![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?logoColor=black)](https://catboost.ai/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-E8336B)](https://shap.readthedocs.io/)
[![Agent](https://img.shields.io/badge/Agent-Claude%20tool%20use-D97757?logo=anthropic&logoColor=white)](https://docs.anthropic.com/)
[![Data](https://img.shields.io/badge/Data-real%20observations-2E7D32)](#data)

<img src="docs/assets/overview.png" alt="FloodWatch Agent overview" width="95%">

</div>

> [!NOTE]
> **This is a demo** of how agentic AI can be built into flood watch and warning
> workflows. It is a research prototype trained on one month of data, not an
> operational warning system.

FloodWatch Agent is an end-to-end pipeline that turns raw weather radar and
numerical forecast data into flood-risk scores for every drainage unit of a
city, and lets you ask about the risk in plain language. It is built and tested
on a real urban basin in southwest Seoul during August 2022, the month of
Seoul's record 8 August flood.

## ✨ Key features

- **Two-tier alerts.** A *Flood Watch* tier driven by observed radar rainfall
  and a *Flood Warning* tier driven by 12-hour forecast rainfall, following
  Seoul's two-level flood alert system.
- **Real data, end to end.** Raw KMA radar and forecast archives are decoded
  and matched to 29,816 drainage units. Labels come from Seoul's official
  flood-trace survey. No synthetic data.
- **Ensemble with uncertainty.** Each tier combines LightGBM, XGBoost, CatBoost
  and Random Forest; the spread between them is reported with every score.
- **Explainable.** SHAP values show which rainfall and land-surface features
  drive each unit's risk.
- **Agent that cannot invent numbers.** The LLM agent only selects tools and
  writes the briefing. Every score comes from deterministic lookup tools over the
  saved model outputs.
- **Dashboard.** A plain HTML card per date, generated without any LLM.

## 🗺️ Study area and data <a id="data"></a>

| | |
|---|---|
| Area | Southwest Seoul (Gwanak, Guro, Yeongdeungpo, Dongjak), about 56 km² |
| Units | 29,816 drainage units |
| Period | August 2022 |
| Observed rain | KMA HSP radar rainfall, 500 m, 10 min |
| Forecast rain | KMA LDAPS, about 1.5 km, 03 KST run, 12 h ahead |
| Labels | Seoul flood-trace survey 2022 (spatial join per unit and date) |
| Static features | Impervious surface, land-use classes, terrain, unit shape |

The raw data are not redistributed in this repository.

## 📊 Results

Chronological holdout: trained on 1–24 August 2022, tested on 25–31 August
(208,712 unit-days, 295 flooded, base rate 0.14%).

| Tier | Input | ROC-AUC | PR-AUC | vs. random |
|---|---|:---:|:---:|:---:|
| 🟢 Flood Watch | observed radar rain | 0.730 | 0.039 | 28× |
| 🔴 Flood Warning | forecast rain | 0.735 | 0.059 | 42× |

<table>
<tr>
<td align="center"><img src="docs/assets/shap_watch.png" width="100%"><br><sub>Flood Watch: daily and 7-day antecedent rain lead</sub></td>
<td align="center"><img src="docs/assets/shap_warning.png" width="100%"><br><sub>Flood Warning: forecast peak hourly rain leads</sub></td>
</tr>
</table>

## 🤖 The agent

Ask a question and the agent calls both tiers, compares them, and answers three
things: **where** the risk is concentrated, **why** (top SHAP drivers), and
**what** alert level fits.

```bash
python run.py ask "What's the flood risk on 2022-08-27?"
```

Tools available to the agent: `flood_watch_risk`, `flood_warning_risk`,
`list_available_dates`.

## 🚀 Quick start

```bash
git clone https://github.com/yixi-k/FloodWatch_Agent.git
cd FloodWatch_Agent
pip install -r requirements.txt
cp .env.example .env     # add your API key, and data paths if they are not in ./data
```

Every step runs through one entry point:

```bash
python run.py hsp                    # radar rain    -> drainage units
python run.py ldaps                  # forecast rain -> drainage units
python run.py labels                 # flood labels
python run.py features               # one table per unit and day
python run.py train watch            # Flood Watch tier
python run.py train warning          # Flood Warning tier
python run.py evaluate watch         # ROC / PR / SHAP figures and notes
python run.py dashboard 2022-08-27   # HTML dashboard card
python run.py ask "What's the flood risk on 2022-08-27?"
```

## 📁 Repository layout

```
FloodWatch_Agent/
├── run.py                       single entry point for every step
├── floodwatch/
│   ├── config.py                all paths and settings (override in .env)
│   ├── data/
│   │   ├── hsp_to_units.py      decode radar rainfall, match to drainage units
│   │   ├── ldaps_to_units.py    decode forecast GRIB, match to drainage units
│   │   ├── build_labels.py      flood labels from the flood-trace survey
│   │   └── build_feature_table.py
│   ├── models/
│   │   ├── ensemble.py          4-model ensemble + SHAP
│   │   ├── train.py             train the Watch or Warning tier
│   │   └── evaluate.py          evaluation figures and notes
│   └── agent/
│       ├── tools.py             deterministic query tools
│       ├── llm_agent.py         LLM agent with tool calling
│       └── dashboard.py         HTML dashboard card
├── docs/assets/                 README figures
├── requirements.txt
└── .env.example
```

## ⚠️ Limitations

- One month of data; most flood labels come from the 8 August event, which is
  in the training period, so the test scores are a hard, conservative estimate.
- Uncertainty is the spread between four models, not a calibrated interval.
- Predictions cover only the 25–31 August 2022 test window.

## 🙏 Data credits

Korea Meteorological Administration (HSP radar rainfall, LDAPS forecasts) and
Seoul Metropolitan Government (flood-trace survey).
