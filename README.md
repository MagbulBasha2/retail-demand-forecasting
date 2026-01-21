# 🛒 Retail Store Item Demand Forecasting

## 📌 Project Overview
This project focuses on **forecasting future product demand** for retail stores using historical sales data.  
The goal is to help retailers **optimize inventory management** by predicting sales in advance and classifying demand into **Overload, Normal, and Underload** categories.

The solution is built as an **end-to-end Machine Learning system**, starting from raw data preprocessing to model deployment using a web application.

---

## 🎯 Business Problem
Retail stores often face challenges such as:
- Overstocking → storage cost and wastage
- Understocking → lost sales and poor customer experience

Accurate demand forecasting helps store managers:
- Plan inventory efficiently
- Reduce operational losses
- Make data-driven stocking decisions

---

## 🧠 Solution Approach
1. Analyze historical retail sales data
2. Engineer time-series features (lag & rolling windows)
3. Train a machine learning model to predict future sales
4. Convert predictions into business-friendly demand categories
5. Deploy the model via a Flask web application

---

## 📊 Dataset Description
The dataset contains **5 years of historical sales data** across:
- **10 stores**
- **50 items**

### Key Columns:
- `date` – Date of sale
- `store` – Store identifier
- `item` – Item identifier
- `sales` – Number of units sold

---

## ⚙️ Feature Engineering
To capture real-world sales patterns, the following features were created:

### 🔹 Time-based Features
- Year, Month, Day of Week
- Weekend indicator

### 🔹 Lag Features
- Sales 1 day ago
- Sales 7 days ago
- Sales 14 days ago

### 🔹 Rolling Window Features
- 7-day moving average
- 30-day moving average

These features help the model learn **short-term trends and seasonal demand patterns**.

---

## 🤖 Model Used
### **XGBoost Regression**
The core model predicts **future sales quantity** (numerical value).

**Why XGBoost?**
- Handles non-linear patterns effectively
- Works well with tabular data
- Performs efficiently with engineered features
- Includes built-in regularization to prevent overfitting

---

## 📈 Model Evaluation
The model was evaluated using:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**

Additionally, **actual vs predicted sales plots** were used to visually inspect forecasting accuracy.

---

## 🔮 Future Forecasting
A recursive forecasting pipeline was implemented where:
- Predicted sales are reused to generate future lag features
- Enables long-range forecasting beyond the training period

---

## 🏷️ Demand Classification
Predicted sales values are mapped into:
- **OVERLOAD** – High demand
- **NORMAL** – Expected demand
- **UNDERLOAD** – Low demand

This makes the output **easy to interpret for business users**.

---

## 🚀 Deployment
The trained model is deployed using a **Flask web application** that allows users to:
- Select store and item
- Choose historical or future dates
- View predicted sales and demand category

This enables **non-technical users** to access predictions easily.

---

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Flask
- Matplotlib / Seaborn
- Joblib

---

## 📌 Key Learnings
- Time-series feature engineering (lags & rolling windows)
- Preventing data leakage using time-based train-test split
- End-to-end ML pipeline development
- Deploying ML models for real-world usage

---

## 🔮 Future Improvements
- Add external features such as promotions, pricing, and weather
- Compare performance with LSTM-based forecasting models
- Deploy using cloud services (AWS/GCP)
- Enhance dashboard with interactive visualizations

---

## 👤 Author
**SHAIK MAGBUL BASHA **  
Final Year B.Tech Student  
Interested in Machine Learning & Applied AI

---

