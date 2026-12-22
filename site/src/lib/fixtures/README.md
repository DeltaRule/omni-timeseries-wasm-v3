# Site test fixtures

`weather.csv` — 744 hourly rows (2024-01-01T00:00 … 2024-01-31T23:00 UTC)
with `time, temperature_2m (°C), relative_humidity_2m (%), wind_speed_10m (km/h)`,
used by the seasonal-period regression tests in `pipeline.test.ts`.

Retrieved from the [Open-Meteo historical weather API](https://open-meteo.com/)
(archive endpoint, ERA5-based reanalysis) at 52.52°N, 13.41°E on 2026-12-20.
Open-Meteo data is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this file keeps
the attribution. It is used by the seasonal-period regression tests and is
also bundled into the site's example gallery (`weather_hourly`), so the
shipped `NOTICE` repeats this source, citation, licence and the CSV
SHA-256.
