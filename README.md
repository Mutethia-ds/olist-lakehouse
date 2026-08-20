# Olist Lakehouse

An end-to-end production-minded data engineering, analytics, data science,
and MLOps platform built on Databricks using the Brazilian E-Commerce Public
Dataset by Olist.

## Objective

Build a reliable lakehouse platform capable of:

- Batch and incremental ingestion
- Auto Loader ingestion
- Schema evolution
- Data quality enforcement
- Data quarantine
- Change Data Capture (CDC)
- SCD Type 1 and Type 2
- Dimensional modelling
- SQL-based analytical data products
- Customer analytics
- Forecasting
- NLP and review analytics
- Geospatial analytics
- Machine learning
- MLflow experiment tracking
- Model registry
- Batch inference
- Model monitoring
- Data and model drift detection
- Automated retraining
- CI/CD
- Testing
- Data governance
- Observability

## Architecture

```text
Sources
   |
   v
Landing
   |
   v
Bronze
   |
   +---- Data Quality / Quarantine
   |
   +---- CDC
   |
   v
Silver
   |
   +---- Dimensions
   +---- Facts
   |
   v
Gold
   |
   +---- Analytics
   +---- Genie
   +---- ML Features
            |
            v
         ML Model
            |
            v
       Predictions
            |
            v
       Monitoring
