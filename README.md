# Grid_Firming
PPA Grid Firming with BESS, PV and LSTM Forecasting

Hourly firming of a Power Purchase Agreement (PPA) using a battery energy storage system (BESS), a designed 1 MW PV park and the national grid.

Overview

The system must deliver a hypothetical PPA target of 0.1 MW every hour, using PV output, BESS discharge or power purchased from the national grid. Surplus PV is exported. The optimization minimizes both the deviation from the PPA target and the total cost of purchased power.

Workflow
Data collection: weather_api retrieves data from the Open-Meteo API.
Forecasting: an LSTM uses the previous 72 hours to predict the next 24 hours of air temperature, wind speed and the log-transformed DNI and DHI indices (k_DNI_log, k_DHI_log).
Receding-window forecasting: the window advances hour by hour, keeping only the first predicted hour of each forecast.
Irradiance reconstruction: GHI is not predicted directly. It is calculated from the solar zenith angle and the predicted irradiance parameters.
PV modelling: the resulting weather data is passed to the PV park model to calculate hourly output.
Price simulation: get_price_curve_24hour generates a synthetic cosine-based daily price curve.
Firming optimization: PV output and prices are used to schedule BESS operation, grid purchases and exports.
Live loop: each time the hour changes, the program returns the BESS action that minimizes deviation and cost.
System Specifications
Parameter	Value
PV park (nominal)	1 MW AC
BESS power	1 MW
BESS energy capacity	4 MWh [4 hour]
State-of-charge limits	0.95 to 3.85 MWh 
Initial state of charge	1.1 MWh
Charging efficiency	0.95
Discharging efficiency	0.90
PPA target	0.1 MW, constant each hour
Time step	1 hour

AC output rarely approaches the 1 MW nominal rating because of weather conditions and system efficiencies.

LSTM Model

Best hyperparameters found during tuning:

Hyperparameter	Value
LSTM layers	2
Units (layer 1 / 2)	49 / 90
Learning rate	0.00425
Dropout	0.127
Forecast Evaluation

Each predicted variable is evaluated with a skill score:

skill_score = 1 - MAE_model / MAE_baseline

The baseline repeats the values of the previous 24 hours. A score above 0 means the LSTM has a lower error than the baseline.

Predicted variable	Skill score	MAE reduction vs. baseline
k_DHI	0.332	33.2%
Wind speed	0.170	17.0%
Air temperature	0.118	11.8%
k_DNI	0.058	5.8%

All four variables improve on the baseline, with the largest gain for the DHI index and only a marginal one for the DNI index.

Assumptions and Limitations
The PPA profile is hypothetical.
Electricity prices are simulated and do not represent real market data.
Forecast errors, particularly for DNI, affect the PV estimate and therefore the schedule.
Results should not be used for operational or investment decisions without validation.
Data Attribution

Weather data by Open-Meteo.com, licensed under CC BY 4.0. The data is processed in this project (transformed and used for forecasting).
