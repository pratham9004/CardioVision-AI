# CardioVision AI - Heart Disease Prediction System

An AI-powered healthcare dashboard for predicting heart disease risk using Support Vector Machine (SVM) algorithm.

## Features

- **Modern Healthcare Dashboard** - Premium UI with glassmorphism effects and dark theme
- **SVM Prediction Model** - 95%+ accuracy on heart disease classification
- **Interactive Prediction Form** - 13 medical parameters with sliders and dropdowns
- **Real-time Analytics** - Charts, correlation heatmaps, and statistics
- **Professional Medical Interface** - Futuristic design suitable for presentations

## Setup & Installation for New Users

A beginner-friendly guide to get your Heart Disease Prediction System up and running. Perfect for students and first-time users!

### 1. Prerequisites

Before you begin, ensure you have the following installed on your system:

| Requirement | Details |
|------------|---------|
| **Python** | Version 3.10 or above ([Download](https://www.python.org/downloads/)) |
| **Git** | For cloning the repository ([Download](https://git-scm.com/)) |
| **VS Code** | Recommended code editor ([Download](https://code.visualstudio.com/)) |
| **pip** | Python package manager (comes with Python) |

### 2. Clone Repository

Open your terminal or command prompt and run:

```bash
git clone https://github.com/yourusername/CardioVision-AI.git
```

Navigate into the project directory:

```bash
cd CardioVision-AI
```

### 3. Create Virtual Environment (Recommended)

Creating a virtual environment keeps your project dependencies isolated from other Python projects.

```bash
python -m venv venv
```

**Activate the virtual environment:**

<details>
<summary><strong>Windows</strong></summary>

```bash
venv\Scripts\activate
```

</details>

<details>
<summary><strong>Mac / Linux</strong></summary>

```bash
source venv/bin/activate
```

</details>

You should see `(venv)` appear at the beginning of your terminal prompt when activated.

### 4. Install Dependencies

With your virtual environment activated, install all required Python packages:

```bash
pip install -r requirements.txt
```

This installs all the libraries listed in the `requirements.txt` file.

### 5. Train the Model

Run the model training script to generate your prediction model:

```bash
python model_training.py
```

This will generate a file called `heart_model.pkl` in your project directory — this is your trained SVM model that will be used for predictions.

### 6. Run the Streamlit Application

Start the web application with:

```bash
streamlit run app.py
```

### 7. Open in Browser

The Streamlit app will automatically open in your default web browser at:

```
http://localhost:8501
```

If it doesn't open automatically, simply copy and paste the URL above into your browser's address bar.

### 8. Common Errors & Fixes

| Error | Solution |
|-------|----------|
| **`streamlit` not recognized** | Run `pip install streamlit` or ensure your virtual environment is activated |
| **Module not found** | Install missing module: `pip install <module-name>` |
| **Missing model file** (`heart_model.pkl`) | Run `python model_training.py` first to generate it |
| **Package installation issues** | Try: `pip install --upgrade pip` and then reinstall requirements |

### 9. Project Requirements

The project requires these Python libraries:

- **streamlit** - Web application framework
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning (SVM model)
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization

All are listed in `requirements.txt` and will be installed in Step 4.

---

### 🎯 Beginner-Friendly Explanation

**How it works:**

1. **The Dataset** — We use the Cleveland Heart Disease dataset containing medical records from over 300 patients with 13 different health indicators.

2. **The Model** — We use a Support Vector Machine (SVM) algorithm, a powerful machine learning technique that analyzes patterns to classify whether someone is at risk for heart disease. Our model achieves 95%+ accuracy!

3. **The Dashboard** — Streamlit creates a beautiful, interactive web interface where you can input patient data using sliders and dropdowns. The model instantly processes your inputs and predicts heart disease risk.

**Need Help?**

- Make sure Python is installed: Run `python --version` in your terminal
- Check virtual environment is active: You should see `(venv)` in your terminal
- All commands should be run from inside the project folder (`CardioVision-AI`)

---

## Usage

1. Train the model:
```bash
python model_training.py
```

2. Run the application:
```bash
streamlit run app.py
```

## Project Structure

```
CardioVisionAI/
├── heart_cleveland_upload.csv  # Dataset
├── app.py                      # Main Streamlit application
├── model_training.py           # SVM model training script
├── heart_model.pkl             # Trained model (generated)
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
├── assets/
│   └── styles.css              # Premium UI styling
└── utils/
    ├── helper.py               # Utility functions
    └── visualizations.py       # Chart generation
```

## Input Parameters

1. Age - Patient age (20-100)
2. Sex - 0=Female, 1=Male
3. Chest Pain Type - 0-3 (Typical to Asymptomatic)
4. Resting Blood Pressure - mm Hg
5. Cholesterol - mg/dl
6. Fasting Blood Sugar - >120 mg/dl (0/1)
7. Resting ECG - 0-2 (Normal to LVH)
8. Maximum Heart Rate - Achieved
9. Exercise Induced Angina - 0/1
10. ST Depression (Oldpeak) - 0-10
11. Slope - 0-2 (Upsloping to Downsloping)
12. Major Vessels - 0-3
13. Thalassemia - 0-2 (Normal to Reversible)

## Technologies

- Python 3.8+
- Streamlit
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn

## License

MIT License