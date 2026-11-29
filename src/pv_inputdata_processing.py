def log_transform(df, name):                   # log_transform for minimizing skewness in LSTM training
    new_col = name + "_log"
    df[new_col] = np.log1p(df[name]) 
    df.drop(columns=[name], inplace=True)  
    return df

def compute_IR(df):                             # computing Infrared Irradiance from cloud cover parameter provided by weather_api
    sigma = 5.67e-8 # Boltzmann constant
    # Convert temperature to Kelvin
    T_k = df["temp_air"] + 273.15

    # Saturation vapor pressure (Pa)
    e_s = 611.2 * np.exp((17.67 * df["temp_air"]) / (df["temp_air"] + 243.5))

    # Actual vapor pressure (Pa)
    e = df["relative_humidity"] / 100 * e_s

    # Clear-sky emissivity (Brutsaert)
    eps_cs = 1.24 * (e / T_k)**(1/7)

    # Cloud cover fraction
    c = df["cloud_cover_mid"] / 100

    # Cloud-corrected emissivity
    eps = eps_cs * (1 + 0.22 * c**2)

    # Longwave downward radiation IR(h)
    ir = eps * sigma * T_k**4

    return ir


# Dataframe preparation for PV park AC generation

def data_frame_preprocessing(df, latitude, longitude):
    scaling_features = ["relative_humidity",
                    "IR(h)", "pressure"]
  
    scaling_features_targets = ["temp_air", "wind_speed", "k_DNI_log",
                            "k_DHI_log"]
    df["time"] = df.index
    df["datetime"] = pd.to_datetime(df["time"])
    hours = df["datetime"].dt.hour

    # sin / cos cyclical time
    df["hour_sin"] = np.sin(2*np.pi*hours/24)
    df["hour_cos"] = np.cos(2*np.pi*hours/24)

    # clear_sky index k
    times = pd.to_datetime(hours.index)
    location = pvlib.location.Location(latitude, longitude)
    clear_sky_index = location.get_clearsky(times=times, model="ineichen")
    df["k_DNI"] = np.where(clear_sky_index["dni"]==0, 0, df["dni"]/clear_sky_index["dni"])
    df["k_DHI"] = np.where(clear_sky_index["dhi"]==0, 0, df["dhi"]/clear_sky_index["dhi"])

    # GHI, irrelevant column drop
    df = df.drop(columns=["time", "datetime", "ghi", "dni", "dhi"])

    # wind_direction replacement [sin, cos]
    df["dir_x"] = np.cos(2*np.pi*df["wind_direction"]/360)
    df["dir_y"] = np.sin(2*np.pi*df["wind_direction"]/360)
    df = df.drop(columns=["wind_direction"])

    # log_transform k_DNI, k_DHI
    df = log_transform(df, "k_DNI")
    df = log_transform(df, "k_DHI")

    # is_day df creation 
    is_day_times = pd.to_datetime(df.index)
    solpos = pvlib.solarposition.get_solarposition(is_day_times, latitude, longitude)
    zenith_rad_df = pd.DataFrame(np.radians(solpos["apparent_zenith"]), index=df.index)
    is_day = zenith_rad_df <= (17.0 * np.pi / 36.0) # 85degrees
    is_night = ~is_day

    # is_day for predictions
    last_timestamp = df.index[-1]
    next_24hours_index = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), 
                                       periods=24, freq="h"
                                       )
    solpos_pred = pvlib.solarposition.get_solarposition(next_24hours_index, latitude, longitude)
    zenith_rad_df_pred = pd.DataFrame(np.radians(solpos_pred['apparent_zenith']), index=next_24hours_index)
    is_day_pred = zenith_rad_df_pred <= (17.0 * np.pi / 36.0)
    is_night_pred = ~is_day_pred

    # scaling correctly
    df[scaling_features] = scaler_features.transform(df[scaling_features])
    df[scaling_features_targets] = scaler_targets.transform(df[scaling_features_targets])

    # reshaping to 3D (1, 72, 11)
    df = df.values.reshape(1, 72, 11)

    # model feed & predictions
    y_pred_sc_log = weather_model.predict(df) # prediction shape -> (1,24,4)
    # reshaping predictions
    y_pred_sc_log = y_pred_sc_log.reshape(24, 4)
    # Unscaling
    y_pred_orig = scaler_targets.inverse_transform(y_pred_sc_log)
    # Exponentiate
    y_pred_orig[..., 2:] = np.expm1(y_pred_orig[..., 2:])

    # Setting night points to 0 for k_DNI, k_DHI
    is_night_pred = is_night_pred.values.flatten()
    y_pred_orig[is_night_pred, 2] = 0
    y_pred_orig[is_night_pred, 3] = 0

    # DNI, DHI original calculation
    clear_sky_index_pred = location.get_clearsky(times=next_24hours_index, model="ineichen")
    y_pred_orig[:, 2] *= clear_sky_index_pred["dni"]
    y_pred_orig[:, 3] *= clear_sky_index_pred["dhi"]

    # GHI calculation using zenith_radian
    Ghi = y_pred_orig[:, 2] * np.cos(zenith_rad_df_pred.values.flatten()) + y_pred_orig[:, 3]
    Ghi = Ghi.reshape(24,1)

    y_pred_tot = np.concatenate([y_pred_orig, Ghi], axis=1) # prediction shape -> (24,5)
  
    return (pd.DataFrame(y_pred_tot, columns=["temp_air", "wind_speed", "dni", "dhi", "ghi"], 
                         index=next_24hours_index))
