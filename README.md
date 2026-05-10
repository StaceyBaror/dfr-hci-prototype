# DFR-HCI: A Forensic-Ready Microservice Architecture for Communication-Based Cybercrime Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

Prototype implementation of the DFR-HCI framework accompanying the paper:

Baror, S. O., Ikuesan, R., and Venter, H. S. (2025).
DFR-HCI: A Forensic-Ready Microservice Architecture for
Communication-Based Cybercrime Detection.
Forensic Science International (under review).

---

## Repository Scope

This repository contains the prototype implementation and dataset
construction pipeline only. In accordance with journal data policies:

- No raw, intermediate, or processed dataset files are distributed
- No trained model artifacts or evaluation outputs are included
- All datasets can be fully regenerated from public sources using
  the scripts in thesis_dataset/dataset_pipeline/

---

## Repository Structure

| Folder | Description |
|---|---|
| thesis_dataset/dataset_pipeline/ | Reproducible dataset pipeline: download, preprocess, split, verify |
| gateway/ | FastAPI entry point and routing (implements Gateway API Service) |
| services/ | Modular microservices: NLP preprocessing, feature engineering, detection, training, reporting |
| webui/ | Web interface for upload, dashboard, and alert inspection |
| eval/ | Evaluation scripts including latency benchmarking |
| scripts/ | Utility scripts including check_splits.py and make_minimal_bib.py |
| ops/ | Docker Compose deployment and environment configuration |
| data/ | Placeholder directory structure only, no data files distributed |
| docs/ | API specification and supporting documentation |

---

## Dataset Pipeline

The supervised corpus of 5,050 messages used in the paper can be
fully regenerated from public sources. Run in this order from the
repository root:

    python thesis_dataset/dataset_pipeline/download_datasets.py
    python thesis_dataset/dataset_pipeline/preprocess.py
    python thesis_dataset/dataset_pipeline/split_train_test.py
    python thesis_dataset/dataset_pipeline/scripts/check_splits.py

See thesis_dataset/dataset_pipeline/README.md for full details.

---

## Running the Prototype

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python services/train/train.py
    uvicorn gateway.main:app --reload

Access the web interface at http://localhost:8000

---

## Architecture

The DFR-HCI prototype implements a three-phase forensic pipeline:

Phase A: Gateway API Service, Monitor Message Service,
Upload Cybercrime Data Service, Incident Log File Service

Phase B: NLP Preprocessing Service, Feature Engineering Service,
Cybercrime Data Analytics Service

Phase C: Training and Learning Service, Supervised Detection Service,
Incident Trigger Service, Notification Service

All services use FastAPI with asynchronous event messaging for
Phase C trigger propagation.

---

## Public Dataset Sources

| Dataset | URL |
|---|---|
| UCI SMS Spam Collection | https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection |
| UCI Phishing Websites | https://archive.ics.uci.edu/ml/datasets/Phishing+Websites |
| Enron Email Dataset | http://www.cs.cmu.edu/~enron/ |
| CFPB Consumer Complaints | https://www.consumerfinance.gov/data-research/consumer-complaints/ |

---

## Citation

Baror, S. O., Ikuesan, R., and Venter, H. S. (2025).
DFR-HCI: A Forensic-Ready Microservice Architecture for
Communication-Based Cybercrime Detection.
Forensic Science International (under review).

---

## License

MIT License. See LICENSE for details.
