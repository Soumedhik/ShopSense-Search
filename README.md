# ShopSense Search

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ShopSense Search is an interactive semantic product search experience that blends transformer-based retrieval, hybrid structured features, and human-in-the-loop reranking. The project packages a production-style search engine, research notebooks, and supporting assets into a cohesive, GitHub-ready repository so teams can explore, adapt, and extend intelligent product discovery workflows.

## ✨ Highlights

- Dual-encoder semantic retrieval coupled with cross-encoder reranking for high-quality matches.
- Attribute-aware reranking loop with user feedback, caching, and sparse feature fusion.
- Structured project layout with modular Python package, runnable CLI, notebooks, and docs.
- Artifact management for embeddings and session logs, ready for experimentation or demos.

## 📦 Installation

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Usage

Run the interactive demo from the project root. The script automatically picks up data from `data/raw` and caches artifacts in `artifacts/`.

```powershell
python scripts/run_product_search.py --enable-evaluation
```

Optional arguments:

- `--data-path`: custom directory containing `query.csv`, `product.csv`, and optional `label.csv`.
- `--artifacts-path`: override where embeddings and session logs are stored.
- `--batch-size` / `--cache-size`: tune performance for different hardware profiles.

## 🗂️ Repository Structure

```
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── assets/
│   ├── Untitled-2025-06-18-1254.png
│   └── Untitled-2025-06-18-1257.excalidraw
├── data/
│   └── raw/
│       ├── label.csv
│       ├── product.csv
│       └── query.csv
├── docs/
│   ├── README.md
│   └── c4ee7c02-a657-44ce-a4c2-978db1b3eac5.pdf
├── notebooks/
│   ├── README.md
│   ├── semantic-search.ipynb
│   └── semantic-search-with-qdrantclient.ipynb
├── scripts/
│   ├── README.md
│   └── run_product_search.py
├── src/
│   └── product_search/
│       ├── __init__.py
│       ├── cache.py
│       └── engine.py
├── tests/
│   ├── conftest.py
│   └── test_imports.py
└── artifacts/
```

### Directory Notes

- `src/product_search/`: importable package powering the interactive engine.
- `scripts/`: operational helpers, including the CLI entry point.
- `notebooks/`: research and prototyping notebooks for semantic search and Qdrant experiments.
- `data/raw/`: tab-separated data dumps used by the engine (ignored by Git for large files).
- `assets/` & `docs/`: visuals, diagrams, and supporting project documentation.
- `tests/`: pytest-based smoke tests ensuring the package is importable.

## 🔧 Development

Run the quick smoke test suite after making changes:

```powershell
python -m pytest
```

When adding new modules under `src/`, prefer the existing caching and artifact helpers for consistency. Use the notebooks to validate experimental ideas before integrating them into the package.

## 📚 Dependencies

See [`requirements.txt`](requirements.txt) for pinned versions. Core runtime components include:

- `sentence-transformers`, `torch`, `scikit-learn`, and `scipy` for neural search and feature engineering.
- `qdrant-client[fastembed]` and `ranx` for vector database experiments and retrieval evaluation.
- `tqdm`, `psutil`, and standard scientific Python tooling for monitoring and utilities.

## 🤝 Contributing

1. Fork the repository and create a feature branch.
2. Add or update tests in `tests/` to cover your changes.
3. Run `python -m pytest` to ensure the suite passes.
4. Submit a pull request with a clear summary of your updates.

## 🛡️ License

This project is released under the [MIT License](LICENSE). Replace the placeholders in the license file with your details before distributing.

## 🧪 Suggested Next Steps

- Add automated evaluation pipelines that log MAP@K across stored queries.
- Extend the CLI with a non-interactive mode for batch inference.
- Integrate a lightweight web UI (e.g., FastAPI + React) for richer demos.
