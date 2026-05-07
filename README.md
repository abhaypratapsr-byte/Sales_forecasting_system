🚀 Sales Forecasting API System
End-to-End Time-Series Forecasting & FastAPI Deployment Project

A production-style machine learning forecasting system for predicting the next 8 weeks of state-wise beverage sales across the United States using XGBoost, Facebook Prophet, and FastAPI REST APIs.

📌 Project Overview

This project demonstrates a complete Machine Learning + Time-Series Forecasting pipeline capable of:

✅ Processing historical sales data
✅ Engineering forecasting features
✅ Training multiple forecasting models
✅ Comparing model performance
✅ Selecting the best model automatically
✅ Serving predictions using FastAPI APIs
✅ Providing live Swagger documentation

The system forecasts future weekly beverage sales for U.S. states and dynamically selects the best-performing forecasting model for prediction generation.

🎯 Project Objectives

The major objectives of this project are:

Forecast future beverage sales for U.S. states
Build a scalable forecasting pipeline
Compare multiple forecasting techniques
Automatically select best-performing models
Deploy forecasting through REST APIs
Demonstrate end-to-end ML system development


✨ Key Features

📈 Forecasting Features
State-wise sales forecasting
8-week future predictions
Multi-model forecasting architecture
Automatic best-model selection
Time-series feature engineering
Real-time API inference

⚙️ Backend Features
FastAPI REST APIs
Swagger UI documentation
Serialized model loading
JSON-based forecasting responses
Modular project architecture

📊 Analytics Features
Model comparison metrics
Feature importance visualization
Forecast plots
Performance evaluation reports


🏗️ Project Architecture

                 ┌──────────────────┐
                 │ Historical Data  │
                 └────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Data Preprocessing│
                └────────┬──────────┘
                         │
                         ▼
               ┌────────────────────┐
               │ Feature Engineering│
               └────────┬───────────┘
                        │
                        ▼
          ┌──────────────────────────────┐
          │ Forecasting Model Training   │
          │ XGBoost | Prophet | Others   │
          └────────────┬─────────────────┘
                       │
                       ▼
             ┌─────────────────────┐
             │ Model Comparison    │
             │ MAE | RMSE | R²     │
             └─────────┬───────────┘
                       │
                       ▼
             ┌─────────────────────┐
             │ Best Model Selection│
             └─────────┬───────────┘
                       │
                       ▼
               ┌──────────────────┐
               │ Saved Artifacts  │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │ FastAPI Backend  │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │ Forecast APIs    │
               └──────────────────┘



🗂️ Project Structure
forecasting_system/
│
├── app/
│   ├── main.py
│   ├── preprocess.py
│   ├── train.py
│   ├── train_xgb.py
│   ├── train_prophet.py
│   ├── train_sarima.py
│   ├── train_lstm.py
│   └── model_selector.py
│
├── data/
│   └── Forecasting.xlsx
│
├── saved_models/
│   ├── xgb.pkl
│   ├── state_map.pkl
│   ├── best_model_per_state.csv
│   ├── model_comparison.csv
│   ├── plot_feature_importance.png
│   ├── plot_model_comparison.png
│   └── plot_top5_states.png
│
├── notebooks/
│
├── requirements.txt
├── Dockerfile
└── Forecasting_Documentation.docx

🧠 Technologies Used
TechnologyPurposePythonCore ProgrammingPandasData ProcessingNumPyNumerical ComputingXGBoostML ForecastingProphetTime-Series ForecastingFastAPIREST API BackendJoblibModel SerializationSwagger UIAPI DocumentationMatplotlibVisualizationScikit-learnEvaluation Metrics

📂 Dataset Description
The project uses an Excel dataset containing:


Weekly beverage sales


State-wise records


Historical trends


Time-series observations


Dataset Characteristics
AttributeDescriptionData TypeWeekly Time-SeriesScopeU.S. StatesFormatExcel (.xlsx)Forecast Horizon8 Weeks

⚡ Feature Engineering
Feature engineering is a critical component of this forecasting system.
The following time-series features were generated:

🔁 Lag Features
Previous sales values are used as predictors.
Examples:
lag_1lag_2lag_4
These features help models learn temporal dependencies.

📉 Rolling Statistics
Rolling windows help capture trends and volatility.
Generated features:
rolling_meanrolling_std

📅 Date Features
Date-based patterns were extracted:


week


month


quarter


year



⏳ Time-Series Split
Chronological train-test splitting was used instead of random sampling to preserve time dependencies.

🤖 Forecasting Models Used

1️⃣ XGBoost
XGBoost is used as the primary regression-based forecasting model.
Why XGBoost?
✅ Fast training
✅ Excellent performance on tabular data
✅ Handles engineered features effectively
✅ Robust forecasting capability
Used For


Trend learning


Sales prediction


State-level forecasting



2️⃣ Facebook Prophet
Facebook Prophet is a decomposable forecasting model designed for time-series analysis.
Why Prophet?
✅ Handles seasonality automatically
✅ Captures trends effectively
✅ Easy forecasting workflow
Used For


Seasonal forecasting


State-specific forecasting


Trend decomposition



3️⃣ SARIMA
SARIMA forecasting module was implemented in the architecture.
⚠️ Final execution was disabled due to:


Local RAM limitations


Storage constraints


Computational overhead



4️⃣ LSTM
An LSTM deep-learning forecasting module was also implemented.
⚠️ Final execution was disabled because:


TensorFlow dependency conflicts


High storage usage


Hardware limitations



📏 Model Evaluation Metrics
The system evaluates models using:
MetricDescriptionMAEMean Absolute ErrorRMSERoot Mean Squared ErrorR²R-Squared Score
Best Model Criteria
The model with the lowest MAE is selected as the best-performing model.

🌐 FastAPI REST APIs

🔹 Root Endpoint
GET /
Health-check endpoint.

🔹 List States
GET /states
Returns all supported forecasting states.
Example Response
{  "states": [    "Texas",    "California",    "Florida"  ]}

🔹 Model Comparison
GET /model-comparison
Returns best-performing model per state.
Example Response
[  {    "State": "Texas",    "Best_Model": "XGBoost",    "Best_MAE": 3997667.31  }]

🔹 Forecast Endpoint
POST /forecast
Generates future sales forecasts.
Request Body
{  "state": "Texas",  "forecast_weeks": 8}

Example Forecast Response
{  "state": "Texas",  "model_used": "XGBoost",  "forecast_weeks": 8,  "predictions": [    {      "week": 1,      "date": "2023-12-10",      "sales": 866195328    }  ]}

▶️ Running the Project

Step 1 — Create Virtual Environment
python -m venv venv

Step 2 — Activate Environment
Windows
venv\Scripts\activate

Step 3 — Install Dependencies
pip install -r requirements.txt

🏋️ Training Pipeline
Run the master training pipeline:
cd apppython train.py
The pipeline performs:
✅ Data preprocessing
✅ Feature engineering
✅ Model training
✅ Model comparison
✅ Best-model selection
✅ Artifact generation

🚀 Running FastAPI Server
Start the API server:
python -m uvicorn main:app --reload

📘 Swagger Documentation
After starting the server:
Open browser:
http://127.0.0.1:8000/docs
Swagger UI provides:


Interactive API testing


Request schemas


Response examples


Endpoint documentation



💾 Saved Artifacts
The saved_models/ folder stores:
FilePurposexgb.pklTrained XGBoost modelstate_map.pklEncoded state mappingbest_model_per_state.csvBest model per statemodel_comparison.csvModel evaluation metricsplotsVisualization outputs

📊 Visualizations Generated
The project generates:
✅ Feature importance charts
✅ Model comparison plots
✅ Forecast visualizations
✅ Top-state sales plots

⚠️ Challenges Faced
Several real-world challenges were encountered during development:


TensorFlow dependency conflicts


Storage limitations


Large model file sizes


API integration debugging


Time-series preprocessing complexity


Forecast alignment handling



🚧 Limitations
Current limitations include:


SARIMA disabled during final execution


LSTM disabled during final execution


No cloud deployment currently


Forecast tuning can be improved further



🔮 Future Improvements
Future enhancements may include:


Docker deployment


Cloud hosting


Interactive dashboard


Automated retraining pipeline


Hyperparameter optimization


Real-time forecasting


CI/CD integration


Database support



✅ Conclusion
This project successfully demonstrates a complete end-to-end Machine Learning and Time-Series Forecasting system.
The solution includes:
✅ Data preprocessing
✅ Feature engineering
✅ Forecasting model training
✅ Model comparison
✅ REST API deployment
✅ Real-time prediction serving
The system provides scalable APIs capable of generating state-wise sales forecasts dynamically using the best-performing forecasting model.

👨‍💻 Author
Abhishek Singh Rana
MBA — Business Analytics
DBS Global University

📜 License
This project was developed for academic and educational purposes.

