# Airbnb Price Prediction System

## Overview

A Machine Learning-powered web application that predicts Airbnb listing prices based on property characteristics, accommodation capacity, room type, and location.

The application helps users estimate nightly Airbnb prices and discover similar properties through an interactive Streamlit dashboard.

---

## Features

* Predict Airbnb listing prices using Machine Learning
* Dynamic property configuration

  * Guests
  * Bedrooms
  * Bathrooms
  * Beds
* Room type selection
* Location-based filtering
* Stay duration calculation
* Similar property recommendations
* Interactive and user-friendly Streamlit interface

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-Learn
* Streamlit
* Joblib

---

## Machine Learning Workflow

1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Model Training and Evaluation
5. Pipeline Creation
6. Model Serialization using Joblib
7. Streamlit Deployment

---

## Project Structure

```text
airbnb_project/
│
├── app.py
├── utils.py
├── prediction.ipynb
├── requirements.txt
├── README.md
│
├── data/
│   └── listings.csv
│
├── model/
│   └── final_pipeline1.pkl
│
└── screenshots/
    ├── home1.jpg
    ├── prediction.jpg
    └── recom.jpg
```

## Screenshots

### Home Page

![Home Page](screenshots/home1.jpg)

### Price Prediction

![Price Prediction](screenshots/prediction.jpg)

### Recommended Listings

![Recommendations](screenshots/recom.jpg)

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/airbnb-price-prediction.git
cd airbnb-price-prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## Key Inputs Used for Prediction

* Number of Guests
* Bedrooms
* Bathrooms
* Beds
* Room Type
* Neighbourhood
* Stay Duration
* Minimum Nights Requirement
* Availability

---

## Future Improvements

* FastAPI backend integration
* Cloud deployment
* Enhanced recommendation engine
* Price trend analytics
* User authentication and saved searches

---

## Author

**Gowree Sankar**

Machine Learning | Data Analytics | Business Intelligence
