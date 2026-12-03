# Turbofan Jet Engine Remaining Useful Life Prediction

An intelligent predictive maintenance project that uses Deep Learning to estimate the **Remaining Useful Life (RUL)** of turbofan jet engines based on their operating conditions and sensor measurements.

The project uses a Stacked LSTM (Long Short-Term Memory) network to learn patterns in engine degradation and predict how many operating cycles an engine may have left before reaching its end of useful life.

The goal is to explore how time-series modelling can support predictive maintenance and help identify engines that may require closer attention.

## Project Overview

Unexpected engine failures can lead to expensive maintenance, operational delays, and safety concerns. Predictive maintenance aims to address this by using historical and real-time operating data to estimate equipment health.

In this project, I use NASA's C-MAPSS turbofan engine dataset to develop an LSTM-based RUL prediction model and integrate it into an interactive Streamlit application.

## Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Application:** Streamlit
- **Development Environment:** Google Colab, VS Code

## Dataset

The project uses the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset**.

Dataset source: [NASA Turbofan Jet Engine Dataset – Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)

Dataset uploaded by: [behrad3d](https://www.kaggle.com/behrad3d)

The experiments in this project use the **FD001 subset**, which contains simulated run-to-failure engine histories, operating settings, and sensor measurements.

Each engine is represented by a sequence of operating cycles, with sensor readings recorded throughout its lifetime.

## Model Development

The model development process involved:

1. **Exploratory Data Analysis:** Understanding the engine operating histories, sensor measurements, and degradation patterns.
2. **Data Preprocessing:** Separating engine histories, preparing Remaining Useful Life targets, and normalizing the input features.
3. **RUL Engineering:** Calculating RUL from the difference between the engine's maximum cycle and its current cycle. RUL values were capped at 125 cycles for training.
4. **Sequence Generation:** Creating sliding-window sequences of 30 operating cycles for the LSTM model.
5. **Model Training:** Training and comparing different LSTM and GRU architectures.
6. **Model Evaluation:** Evaluating the selected model on held-out engines and the official NASA test dataset.

### Model Selection

Four architectures were experimented with:

- Stacked LSTM
- Unstacked LSTM
- Stacked GRU
- Unstacked GRU

The Stacked LSTM architecture performed best on the validation dataset and was selected for the final application.

## Model Evaluation

The selected Stacked LSTM model was evaluated using the official NASA FD001 test dataset and its corresponding RUL labels.

| Evaluation Metric |   Result |
| ----------------- | -------: |
| MAE               |  14.1688 |
| MSE               | 367.1159 |
| RMSE              |  19.1603 |
| R² Score          |   0.7874 |

These results indicate that the model was able to capture a substantial portion of the variation in engine Remaining Useful Life.

## Streamlit Application

After completing the model development, I started building an interactive application to make the predictions accessible through a simple user interface.

The application currently includes:

- **Engine Data Upload:** Upload an engine's operating history through a CSV file.
- **Input Validation:** Check the number of features, minimum sequence length, missing values, and invalid numerical inputs.
- **RUL Prediction:** Generate an RUL estimate using the trained Stacked LSTM model.
- **Engine Health Status:** Display an illustrative Healthy, Warning, or Critical status based on the predicted RUL.
- **RUL Progress Indicator:** Visualize the estimated remaining useful life relative to a 125-cycle reference.
- **Sensor Analysis:** Explore individual sensor measurements across operating cycles using interactive Plotly charts.
- **RUL Trend Visualization:** Observe how the model's predictions change across successive 30-cycle windows.

The health-status thresholds are application-defined indicators for demonstration purposes, not official NASA maintenance limits.

## Running the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/Vishwa7773/Turbofan-Jet-Engine-Life-Cycle-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Turbofan-Jet-Engine-Lifecycle
```

Use the actual folder name created by Git if it differs.

### 3. Create and activate a virtual environment

```bash
python -m venv .myenv
```

On Windows PowerShell:

```powershell
.myenv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install streamlit tensorflow numpy pandas scikit-learn plotly
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

### Input Data Requirements

The application expects a CSV containing 25 numerical features in the following order:

1. Cycle
2. Three operational settings
3. Twenty-one sensor measurements

The uploaded file must contain at least 30 operating cycles.

**Important:** The feature order must match the order used during model training. The application currently maps uploaded column names by position, so incorrectly ordered columns can produce misleading predictions.

## Project Structure

```text
TurboFan_Jet_Engine_Lifecycle/
│
├── models/
│   ├── stacked_lstm_rul.keras
│   └── rul_scaler.pkl
│
├── utils/
│   ├── __init__.py
│   └── preprocessing.py
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
└── notebook.ipynb
```

*The structure above describes the intended organization of the project. File names may vary slightly in the repository.*

## Current Development Status

- [x] Exploratory Data Analysis and preprocessing
- [x] RUL target engineering
- [x] Sequence generation
- [x] LSTM and GRU model experimentation
- [x] Model evaluation using the official NASA test dataset
- [x] Saving the trained model and scaler
- [x] Streamlit application setup
- [x] CSV upload and input validation
- [x] RUL prediction and engine health indicator
- [x] Sensor data visualization
- [x] RUL trend visualization
- [x] Dashboard layout improvements
- [x] Final application testing and error handling
- [x] Cloud deployment
- [x] Final documentation and screenshots

## Future Improvements

Some improvements I would like to explore:

- Better input validation, including feature-order verification.
- More detailed sensor anomaly analysis.
- Improved visualization of engine degradation patterns.
- Model performance comparison and further hyperparameter tuning.
- Deployment of the application for public access.

## Screenshots
### Home Page
![Home Page](images/Screenshot%202026-12-03%20213159.png)  
### Screenshot 1 
![Screenshot 1](images/Screenshot%202026-12-03%20213240.png)
### Screenshot 2 
![Screenshot 2](images/Screenshot%202026-12-03%20213257.png) 

## Acknowledgements

Thanks to NASA for providing the C-MAPSS turbofan engine simulation dataset, which makes research and experimentation in predictive maintenance possible.

---

**Note:** This is an educational Deep Learning project built for experimentation and demonstration. Its predictions and health indicators should not be used as a substitute for certified aircraft engine inspection or maintenance procedures.
