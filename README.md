# Model Regression Detection System

CI/CD-style regression testing for LLM-powered features.

## Problem

LLM prompt and model changes can silently reduce output quality, increase
latency, break structured responses, or introduce hallucinations.

## Solution

This project evaluates every candidate prompt or model against a versioned
golden dataset, compares the result with an approved production baseline,
and blocks critical regressions before deployment.

## Current Status

Project foundation and typed configuration are complete.

## Planned Capabilities

- Versioned prompts
- Human-reviewed golden dataset
- Deterministic and semantic evaluation
- Baseline comparison
- HTML regression reports
- Slack alerts
- GitHub Actions integration
- Docker support

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
model-regression check-config
pytest
```