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

Project foundation, configuration, and prompt reproducibility/integrity tracking are complete.

## Implemented Capabilities

- Canonical SHA-256 prompt fingerprinting
- Separate complete-configuration and behavioral hashes
- Prompt discovery and version registry
- Duplicate prompt-version detection
- Duplicate prompt-behavior detection
- Secret-safe environment configuration
- Prompt reproducibility metadata attached to classification executions

## Prompt Reproducibility

- `content_hash`: Fingerprints the complete validated prompt configuration.
- `behavior_hash`: Fingerprints only fields affecting model behavior.

## CLI Usage

### Check Configuration
```bash
model-regression check-config
```

### List Prompts
```bash
model-regression prompts list
```

### Inspect Prompt
```bash
model-regression prompts inspect --version classifier-v1
```

### Classify Email
```bash
model-regression classify --provider mock --email "I cannot log in."
```

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
model-regression check-config
pytest
```