%%writefile bess_mpc.py
import numpy as np
import pyomo.environ as pyo
from pyomo.environ import*

def get_price_curve_24h(current_day, current_hour, seed_noise=True):
  """Generates a 24-hour electricity price forecast ($/MWh) starting at

  (`current_day`, `current_hour`), where `current_day` is day of year (0..364)
  and `current_hour` is hour of day (0..23).
  """
  offsets = np.arange(24)
  total_hours_from_day_start = current_hour + offsets

  # Day of year for each hour in the 24h lookahead window
  day_of_year = (current_day + (total_hours_from_day_start // 24)) % 365
  hour_of_day = total_hours_from_day_start % 24

  # Seasonal weights: Winter (~Jan 15 = day 14) vs Summer (~Jul 17 = day 197)
  winter_w = 0.5 * (1.0 + np.cos(2.0 * np.pi * (day_of_year - 14) / 365.0))
  summer_w = 0.5 * (1.0 + np.cos(2.0 * np.pi * (day_of_year - 197) / 365.0))

  base_price = 50.0 + 12.0 * winter_w + 10.0 * summer_w

  morning_amp = 15.0 + 12.0 * winter_w
  morning_peak = morning_amp * np.exp(-((hour_of_day - 8) ** 2) / (2 * 2.0**2))

  solar_dip_amp = 8.0 + 18.0 * summer_w
  solar_dip = -solar_dip_amp * np.exp(
      -((hour_of_day - 13) ** 2) / (2 * 2.5**2)
  )

  evening_center = 18.0 + 1.5 * summer_w
  evening_amp = 22.0 + 14.0 * summer_w + 6.0 * winter_w
  evening_peak = evening_amp * np.exp(
      -((hour_of_day - evening_center) ** 2) / (2 * 2.5**2)
  )

  night_dip = -10.0 * np.exp(-(((hour_of_day - 3) % 24) ** 2) / (2 * 2.0**2))

  prices = base_price + morning_peak + solar_dip + evening_peak + night_dip

  if seed_noise:
    seed = int(current_day) * 100 + int(current_hour)
    rng = np.random.default_rng(seed=seed)
    prices = prices + rng.normal(0.0, 2.5, size=24)

  return np.maximum(prices, 5.0).tolist()





  

def BESS_opt(current_hour_param, current_day_param, pv_park_output):

    """ Returns the first hour results for each 24hour window 
    [Receding Window Methodology]"""

    battery_model = ConcreteModel()
    num_rows = 24 # number of rows == hourly_data_frame.shape
    battery_model.numb = pyo.RangeSet(0, num_rows-1)

    # synthetic cost function for each hour predicted
    hour_int = current_hour_param.hour  # (integer 0..23)

    cost = get_price_curve_24h(current_day=current_day_param, current_hour=hour_int, seed_noise=True)
    battery_model.synth_cost = pyo.Param(battery_model.numb, initialize=cost)

    # forecasted pv_power from PV system
    forecasted_pv_power = (pv_park_output[0] * 25/1e6).clip(lower=0)
    forecasted_pv_power_values = forecasted_pv_power.to_numpy()

    # PPA target power 
    ppa_target_profile = {t: 0.10 for t in range(24)}  # PPA target in MW
    battery_model.P_target = pyo.Param(battery_model.numb, initialize=ppa_target_profile)

    # Params and Vars
    battery_model.heta_c = pyo.Param(initialize=0.95)
    battery_model.heta_d = pyo.Param(initialize=0.90)
    battery_model.Soc_0 = pyo.Param(initialize=1.1, mutable=True) # MWh
    battery_model.P_pv = pyo.Param(battery_model.numb, initialize=forecasted_pv_power_values) # 24-hour forecasted PV power

    battery_model.Pc = pyo.Var(battery_model.numb, domain=Reals, bounds=[0, 1.2]) # MW 
    battery_model.Pd = pyo.Var(battery_model.numb, domain=Reals, bounds=[0, 1.2]) # MW
    battery_model.Soc_t = pyo.Var(battery_model.numb, domain=NonNegativeReals, bounds=[0.95, 3.85]) # MWh
    battery_model.P_grid = pyo.Var(battery_model.numb, domain=NonNegativeReals) # MW
    battery_model.P_bess = pyo.Var(battery_model.numb, bounds=[-1.2, 1.2]) # MW

    # Import variable
    battery_model.P_imp = pyo.Var(battery_model.numb, bounds=(0,1.0)) # MW

    # power overproduction and underproduction variables
    battery_model.e_plus = pyo.Var(battery_model.numb, domain=NonNegativeReals)
    battery_model.e_minus = pyo.Var(battery_model.numb, domain=NonNegativeReals)

    # Binary Variables 
    battery_model.Icp = pyo.Var(battery_model.numb, domain=Binary)
    battery_model.Idp = pyo.Var(battery_model.numb, domain=Binary)



    # Constraints

    def State_charge(battery_model, t):
        if t == 0:
            return battery_model.Soc_t[t] == battery_model.Soc_0
        else:
            return battery_model.Soc_t[t] == battery_model.Soc_t[t-1] + battery_model.heta_c * battery_model.Pc[t] - battery_model.Pd[t]/battery_model.heta_d # MWh
    battery_model.soc_calc = pyo.Constraint(battery_model.numb, rule=State_charge)

    # Charging & Discharging rule
    def charge_discharge_rule(battery_model, t):
        return battery_model.Icp[t] + battery_model.Idp[t] <= 1
    battery_model.ch_dis_rule = pyo.Constraint(battery_model.numb, rule=charge_discharge_rule)

    # Charging limit rule
    def charge_tot_rule(battery_model, t):
        return battery_model.Pc[t] <= battery_model.P_pv[t] + battery_model.P_imp[t]
    battery_model.charging_rule = pyo.Constraint(battery_model.numb, rule=charge_tot_rule)

    # charging rule
    def charge_switch(battery_model, t):
        return battery_model.Pc[t] <= 1.2 * battery_model.Icp[t]
    battery_model.charge_rule = pyo.Constraint(battery_model.numb, rule=charge_switch)

    def discharge_switch_rule(battery_model, t):
        return battery_model.Pd[t] <= 1.2 * battery_model.Idp[t]
    battery_model.discharge_switch_con = pyo.Constraint(battery_model.numb, rule=discharge_switch_rule)


    # non-linear fix
    def Error_fix(battery_model, t):
        return battery_model.P_grid[t] - battery_model.P_target[t] == battery_model.e_plus[t] - battery_model.e_minus[t]
    battery_model.err_fix = pyo.Constraint(battery_model.numb, rule=Error_fix)

    # Power injected from BESS each t
    def P_bess_net_value(battery_model, t):
        return battery_model.P_bess[t] == (battery_model.Pd[t]) - (battery_model.Pc[t]) # positive when discharging & negative when charging
    battery_model.p_bess_net = pyo.Constraint(battery_model.numb, rule=P_bess_net_value)

    # total power available each t
    def P_acc(battery_model, t):
        return battery_model.P_grid[t] == battery_model.P_bess[t] + battery_model.P_pv[t] + battery_model.P_imp[t]
    battery_model.p_accumulating = pyo.Constraint(battery_model.numb, rule=P_acc)

    # Objective function
    def obj_func(battery_model):
        penalty_err = 1000 # penalty for under-production
        return sum(battery_model.e_plus[t] + penalty_err*(battery_model.e_minus[t]) + (battery_model.synth_cost[t] * battery_model.P_imp[t]) for t in battery_model.numb)
    battery_model.objective = pyo.Objective(rule=obj_func, sense=minimize)


    # Solver
    solver = pyo.SolverFactory("cbc", executable=r"C:\Users\miked\.vscode\opt_venv\Cbc-releases.2.10.13-windows-2022-msvs-v17-Debug-x64\bin\cbc.exe")
    results = solver.solve(battery_model)

    # Update SOC_0 with latest value (1st hour SOC_t[0])
    battery_model.Soc_0.set_value(pyo.value(battery_model.Soc_t[0]))
    

    return{
        "P_grid": pyo.value(battery_model.P_grid[0]), 
        "BESS": pyo.value(battery_model.P_bess[0]), 
        "DISCHARGE": pyo.value(battery_model.Pd[0]), 
        "CHARGE": pyo.value(battery_model.Pc[0]), 
        "IMPORT": pyo.value(battery_model.P_imp[0]),
        "PV_OUTPUT":pyo.value(battery_model.P_pv[0])
        }

