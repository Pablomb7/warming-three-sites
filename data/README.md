# Data (not included)

Daily climate values (maximum, minimum and mean temperature) downloaded from
[AEMET OpenData](https://opendata.aemet.es/) as JSON, saved as `.txt` files, one folder per station:

| Station | AEMET id | Folder |
|---|---|---|
| Alicante (urban coast) | 8025 | `data/Datos_Alicante/` |
| Alicante-Elche Airport (open coastal site) | 8019 | `data/Datos_aeropuerto/` |
| Albacete (inland) | 8175 | `data/Datos_albacete/` |

Each script reads one station; point it at another with the `STATION_DATA_DIR` environment variable.
