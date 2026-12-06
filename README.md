# Housing Price Prediction System

A machine learning system that predicts housing prices from location, size, number of rooms and amenities. It includes a Flask web application for live predictions.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Problem Statement](#problem-statement)
- [Technologies Used](#technologies-used)
- [Features](#features)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Model Performance](#model-performance)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)
- [Author](#author)

---

## Project Overview
This project builds a complete machine learning pipeline for house price prediction. Models are trained with Python and scikit-learn on a housing dataset, compared using standard regression metrics, and the best one is served through a web interface.

## Objectives
- Build a complete ML pipeline for price prediction
- Understand regression models and feature importance
- Achieve high accuracy with low error rates
- Perform data preprocessing, training and evaluation

## Problem Statement
Estimating housing prices manually is difficult because many factors influence them at once. This project uses machine learning to provide consistent, data-driven predictions.

## Technologies Used
| Category | Tools |
|---|---|
| Language | Python 3 |
| Data and ML | pandas, numpy, scikit-learn |
| Visualisation | matplotlib, seaborn |
| Web app | Flask, HTML, CSS, JavaScript |

## Features
- **Data preprocessing:** missing value handling, duplicate removal, encoding and scaling
- **Model training:** Linear Regression and Random Forest
- **Model evaluation:** MAE, RMSE, R² score and 5-fold cross-validation
- **Web application** that picks the best model and returns a price with a typical error range

## Dataset
The project expects a CSV file named `Housing.csv` with the following columns:

| Column | Description |
|---|---|
| `price` | Target: house price |
| `area` | Size in square feet |
| `bedrooms`, `bathrooms`, `stories` | Number of rooms and floors |
| `parking` | Number of parking spaces |
| `mainroad` | Main road access (yes/no) |
| `prefarea` | Located in a preferred area (yes/no) |
| `guestroom`, `basement`, `hotwaterheating`, `airconditioning` | Amenities (yes/no) |
| `furnishingstatus` | furnished / semi-furnished / unfurnished |

> **Note:** Save your dataset as `data/Housing.csv`. Any housing dataset with the same columns works, for example the public *Housing Prices Dataset* on Kaggle.

## Project Structure
```
Housing-Price-Prediction-System/
│── data/
│   └── Housing.csv        # Dataset (CSV) - add your own
│── app.py                 # Flask backend (trains models, serves predictions)
│── index.html             # Web frontend
│── requirements.txt       # Python dependencies
│── README.md              # Project documentation
```

## How to Run
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Housing-Price-Prediction-System.git
cd Housing-Price-Prediction-System

# 2. Install dependencies
pip install flask pandas numpy scikit-learn

# 3. Place your dataset at data/Housing.csv

# 4. Start the app
python app.py
```
Open **http://127.0.0.1:5000** in your browser, enter the property details and click **Predict Price**.

## Model Performance
- **Target R² score:** ≥ 0.85
- **Evaluation metrics:** MAE, RMSE, R² score

When `app.py` starts, it prints the metrics for both models in the terminal. Record your results here:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | | | |
| Random Forest | | | |

## Future Improvements
- Deploy as a public web application
- Add a real-time prediction REST API
- Improve accuracy with advanced models (XGBoost, Gradient Boosting) and hyperparameter tuning

## Conclusion
This project demonstrates a complete machine learning workflow for a real-world regression problem and helps users make informed decisions in the real estate domain.

## Author
**Vinukonda Hari Vandana**
B.Tech CSE (Data Science) | ServiceNow Certified Application Developer
[LinkedIn](https://www.linkedin.com/in/hari-vandana-656b36346/)
