# Turbofan-Jet-Engine-Life-Cycle-Prediction
## This repo is under construction   
* **AIM:** This project aims to predict turbofan jet engines remaining life cycles based on current sensor performance.
* **Techstack:** Colab,Python(pandas,numpy,matplotlib,seaborn,sklearn,tensorflow),Long-Short-Term-Memory(LSTM) Architecture.
* **Dataset:** [NASA Turbofan Jet Engine Data Set](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)
* **Data uploaded on Kaggle by:**:[behrad3d](https://www.kaggle.com/behrad3d)
  
## Stage 1: EDA and Model training
1. Update : Normalized the data.  Next Step : Creating data sequences.
2. Update : Model training,Comparison and Evaluation based on splitted test data. Next Step: Evaluation of the model on official NASA RUL file.
3. Final: Model Evaluated on the real world Nasa dataset containg real observations on ject engines, key performance observations:
``` text
Official Test MAE: 14.168800354003906
Official Test MSE: 367.11590576171875
Official Test RMSE: 19.160268937614596
Official Test R2: 0.7874096035957336
```
4. model and MinMaxScaler object saved and downloaded.
5. Ready for further development. Next Step: API and FrontEnd Develoopment and Deployment.  
  
## Stage 2 : UI and Deployment 
1. Update: Environment setup and installing dependencies.  
2. Update: Started writing streamlit UI and loaded the model in the cache.  
3. Update: Added feature-data upload,data validation,model prediction. Next step: Engine Health status and visualizations.  
4. Update: Added Engine health status with progress bar. Next step: Create plots for engine health status based on sensor values.  
5. Update Added Sensor measurement plot for life cycles using plotly. Next step: Create Visualization for the RUL trend.  
  


