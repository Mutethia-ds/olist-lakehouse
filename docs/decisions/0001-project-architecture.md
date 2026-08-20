# ADR-0001: Project Architecture

## Status

Accepted

## Context

The project is intended to demonstrate an end-to-end production-minded
data platform rather than an isolated data engineering or machine learning
exercise.

The platform must support:

- Historical batch processing
- Incremental ingestion
- CDC
- SCD Type 1 and Type 2
- Analytical workloads
- Machine learning
- MLOps
- Testing
- CI/CD
- Governance
- Observability

## Decision

Use a Databricks lakehouse architecture built around:

- Unity Catalog
- Delta Lake
- Lakeflow Declarative Pipelines
- Auto Loader
- AUTO CDC
- SQL materialized views
- MLflow
- Git-based development
- CI/CD

The project will separate:

1. Bronze
2. Silver
3. Gold
4. ML feature engineering
5. ML training
6. ML inference
7. Monitoring

## Consequences

### Positive

- Clear separation of responsibilities
- Reproducible transformations
- Incremental processing
- Governed data assets
- Easier testing
- Easier deployment
- Supports future production migration

### Negative

- More infrastructure and code than a simple notebook project
- Requires additional testing and configuration
- More complex than a single Databricks notebook

## Alternatives Considered

### Notebook-only architecture

Rejected because it does not adequately demonstrate
production software engineering practices.

### Traditional relational warehouse only

Rejected because the project specifically aims to demonstrate
modern lakehouse and streaming capabilities.
