# DataPulse AI

**Turn raw data into clear, actionable insight.**

DataPulse AI is an interactive, end-to-end data science workbench built with Python and Streamlit. Upload a CSV dataset, inspect its quality, explore distributions and relationships, prepare features, train baseline machine-learning models, detect anomalies, and export a concise analysis report — all from one workspace.

> This project runs locally and does not require an external AI API key. Its insights are generated from measurable dataset statistics, not fabricated LLM responses.

## Features

- **Data quality** — dimensions, data types, missing values, duplicate rows, memory usage and column-level profiling.
- **Automated EDA** — numeric summaries, categorical frequencies, histograms, box plots, correlation heatmaps and scatter plots.
- **Data preparation** — configurable missing-value handling, duplicate removal and safe CSV export.
- **Machine learning** — classification and regression workflows with preprocessing pipelines, train/test split, cross-validation, metrics and feature importance where supported.
- **Anomaly detection** — Isolation Forest with configurable contamination and downloadable flagged records.
- **Report export** — generate a Markdown report containing dataset diagnostics and analysis results.
- **Sample dataset** — explore the app immediately without uploading your own file.

## Tech stack

Python · Streamlit · Pandas · NumPy · Scikit-learn · Plotly

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/motivationofficial406-glitch/DataPulse-AI.git
cd DataPulse-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch DataPulse AI
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## How to use

1. Upload a CSV from the sidebar, or select **Use built-in sample data**.
2. Review dataset health on **Overview** and inspect patterns in **Explore**.
3. Configure cleaning choices in **Prepare data** and download the cleaned CSV.
4. Choose a target and task type in **Machine learning** to train and evaluate a model.
5. Run **Anomaly detection** to flag unusual observations.
6. Export a Markdown summary from **Report**.

## Supported model families

| Task | Models |
|---|---|
| Classification | Logistic Regression, Random Forest, Gradient Boosting |
| Regression | Linear Regression, Random Forest, Gradient Boosting |
| Anomaly detection | Isolation Forest |

The application automatically handles numeric and categorical features using scikit-learn preprocessing pipelines. High-cardinality columns are excluded from one-hot encoding to keep training practical.

## Project structure

```text
DataPulse-AI/
├── app.py                 # Streamlit application
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── config.toml        # Theme configuration
```

## Data & privacy

Uploaded data is processed by the running application. No dataset is intentionally sent to a third-party AI service. Avoid uploading confidential or personally identifiable information to any hosted deployment unless you have reviewed its hosting and privacy configuration.

## Limitations

- CSV files are supported in this version.
- Model quality depends on dataset size, target quality and feature relevance.
- Metrics are evaluation estimates, not guarantees of real-world performance.
- The app is designed as an educational and exploratory workbench, not an automated decision system.

## Roadmap

- [ ] Excel and Parquet ingestion
- [ ] Time-series exploration and forecasting
- [ ] Model comparison leaderboard
- [ ] Experiment history and reproducibility
- [ ] Optional database-backed project storage

## Contributing

Issues and pull requests are welcome. For substantial changes, open an issue first to discuss the proposal.

## License

MIT — see [LICENSE](LICENSE).
