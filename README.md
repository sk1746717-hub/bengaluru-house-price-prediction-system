# Bengaluru House Price Prediction & Real Estate System

A portfolio-grade, full-stack predictive system and property search engine for the Bengaluru housing market. This application combines machine learning regression models, sqlite3 user registration and prediction logging, ReportLab PDF generation, Chart.js trends analysis, and an analytical admin dashboard, all unified under a responsive glassmorphism dark theme.

---

## Features

1. **Multi-Model Machine Learning Predictor**:
   * Predicts prices in Lakhs using three models: Linear Regression, Decision Tree, and Random Forest.
   * Compares estimations side-by-side and highlights the best-performing model based on $R^2$ validation accuracy.
   * Interactive feature importance analytics chart.

2. **Expanded Location Hierarchy**:
   * Covers 228 Main Areas with 20-25 Sub-Areas each, totaling 5,000+ geographical combinations.
   * Fallback spelling matching system for unknown locations.

3. **User Authentication & Dashboard**:
   * Secure registration and login with salted bcrypt hashing.
   * User dashboard tracking total query interactions, favorite property type, and a recent prediction logs summary.

4. **Property Search & Filter System**:
   * Dedicated `/search` engine filtering our 25,000-listing catalog by Area, Sub-Area, BHK, Bathrooms, and Property Type.
   * Dynamic double range budget slider from ₹10 Lakhs to ₹5 Crores.
   * Result sorting options (Price, Bedrooms, Bathrooms).

5. **Price Trends Analytics**:
   * Select a location to render an animated Chart.js line chart showing average rate trends over the last 5 years.
   * Displays Average CAGR price growth, lowest, and peak pricing rates.

6. **Similar Property Recommendations**:
   * Valuation results automatically suggest 3-5 similar property recommendations based on weighted parameter distance.

7. **Analytical Admin Panel**:
   * Strictly read-only `/admin` page summarizing registered user counts, prediction logs, search audit counts, and popular categories.

8. **Export Tools**:
   * Streams prediction histories as downloadable CSV spreadsheets.
   * Generates evaluation certificates as high-fidelity ReportLab PDF files.

---

## Technologies Used

* **Backend**: Python 3.x, Flask, SQLite3, Pandas, NumPy
* **Machine Learning**: scikit-learn (Linear Regression, Decision Tree, Random Forest)
* **Frontend**: Vanilla HTML5, CSS3 (Glassmorphism), JavaScript (AJAX, Chart.js)
* **Reporting**: ReportLab (PDF), Matplotlib (Feature Importances Chart)

---

## Installation Steps

1. **Clone or Extract Project**:
   ```bash
   git clone <repository-url>
   cd house_price_predictor
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows (cmd/powershell):
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running Instructions

1. **Retrain Models & Build Dataset**:
   This generates the simulated 25,000 records in `dataset.csv`, trains the pipelines, saves the serialized `model.pkl`, and compiles the feature importance chart:
   ```bash
   python model.py
   ```

2. **Run the Test Suite**:
   ```bash
   python verify_app.py
   ```

3. **Launch the Web Server**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000/` in your browser.

---

## Screenshots Section

*Add screenshots here to document the user flow:*
*   **Predictor Form**: The main glassmorphic form with location fallbacks.
*   **Search Engine**: Double slider and property cards grid.
*   **Price Trends**: Interactive Chart.js line graph.
*   **Admin Analytics**: Read-only analytics counts and model metrics.

---

## Deployment Workflows

### 1. GitHub Setup
1. Initialize a git repository:
   ```bash
   git init
   git add .
   git commit -m "Initialize project"
   ```
2. Create a new repository on GitHub and link the remote:
   ```bash
   git remote add origin <github-repo-url>
   git branch -M main
   git push -u origin main
   ```

### 2. Render Deployment
Render allows hosting Flask applications easily:
1. Log in to **Render** and create a new **Web Service**.
2. Connect your GitHub repository.
3. Configure the following settings:
   * **Environment**: `Python`
   * **Build Command**: `pip install -r requirements.txt && python model.py`
   * **Start Command**: `gunicorn app:app` (Note: Install `gunicorn` or run `python app.py` on host port `0.0.0.0`)
   * **Environment Variables**: Add `SECRET_KEY` with a secure random string.
4. Click **Deploy Web Service**.

### 3. Railway Deployment
1. Log in to **Railway.app** and click **New Project**.
2. Select **Deploy from GitHub repo** and select your repository.
3. Railway automatically detects `requirements.txt` and starts building.
4. If needed, configure the start command in variables: `PORT` is mapped automatically, and Gunicorn/Python runs in the background.

---

## Future Enhancements

* **Database Migration**: Migrate SQLite to Postgres/MySQL for production deployments.
* **Batch Predictions**: Allow users to upload a CSV of parameters to get batch price predictions.
* **Email Verification**: Implement secure verification links during user registration.
