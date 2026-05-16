# Automated LLM Evaluation Harness

A framework designed to benchmark Large Language Model reliability, measure syntax phrasing sensitivity, and run robust automated metric scorings across math, factual recall, and logical reasoning datasets.

## System Architecture
* **Dataset**: 20 core problems featuring 3 distinct phrasing vectors per item (60 test cases total).
* **Scorers**: Hybrid design supporting absolute string extraction validation and deep LLM-as-Judge structural rubrics.
* **Metrics**: Tracks Overall Accuracy and Standard Deviation ($ \sigma $) to compute a precise Phrasing Sensitivity Score.

## Getting Started

### Local Setup
1. Clone the repository and configure dependencies:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows use: source venv/Scripts/activate
   pip install -r requirements.txt
