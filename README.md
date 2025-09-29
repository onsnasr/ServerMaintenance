# ServerMaintenance
ServerMaintenance – Predictive Maintenance with MLOps

This project implements a predictive maintenance system designed to estimate the Remaining Useful Life (RUL) of a server based on sensor data. It combines a machine learning model, an API service, and a web-based dashboard.

Components of the project

A pre-trained XGBoost model for RUL prediction.

A FastAPI backend (rul_api.py) that exposes the /predict_rul endpoint for predictions.

CORS configuration allowing the frontend to communicate with the API.

A frontend dashboard (main.html) that:

Displays CPU, RAM, Temperature, Disk, and Network metrics.

Shows the predicted RUL along with a trend line visualization.

A modular pipeline structure (rul_pipeline/) with:

ingest.py for data ingestion.

rul_pipeline.py for preprocessing, scaling, and prediction.

How it works
The dashboard sends feature data (112 synthetic sensor values) to the FastAPI service. The API uses the trained model to compute the predicted RUL and returns the result. The frontend then visualizes both the live server metrics and the predicted RUL.

Purpose
This project demonstrates the core elements of an MLOps workflow: data ingestion, model deployment, API integration, and visualization. Although the system currently uses synthetic data for testing, it is structured to accept real-time server metrics once connected to a live environment.
