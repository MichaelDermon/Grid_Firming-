def weather_api(start_date_str, end_date_str):
    import openmeteo_requests

    import requests_cache
    from retry_requests import retry

    cache_session = requests_cache.CachedSession('.cache', expire_after = -1)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
            "latitude": 35.338,
            "longitude": 25.1442,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "hourly": ["temperature_2m", "relative_humidity_2m", "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation", "cloud_cover_mid", "wind_speed_10m", "wind_direction_10m", "surface_pressure"],
            "wind_speed_unit": "ms",
        }
    responses = openmeteo.weather_api(url, params = params)
    response = responses[0]

    return response
