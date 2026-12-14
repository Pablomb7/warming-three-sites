# Is warming stronger in the city, at the airport or inland?

[![CI](https://github.com/Pablomb7/warming-three-sites/actions/workflows/ci.yml/badge.svg)](https://github.com/Pablomb7/warming-three-sites/actions/workflows/ci.yml)

Second study from my data analysis internship at **AEMET** (Spanish State Meteorological
Agency), Alicante observatory, February 2026. Full report (Spanish):
[`reports/AEMET_report_warming_three_stations.pdf`](reports/AEMET_report_warming_three_stations.pdf).

## Question

Three AEMET stations with very different surroundings, compared over 30-year periods:

| Station | Setting | Periods |
|---|---|---|
| Alicante (8025) | urban coast, built-up area | 1971–2000, 1981–2010, 1991–2020 |
| Alicante-Elche Airport (8019) | open coastal site, little urban influence | 1971–2000, 1981–2010, 1991–2020 |
| Albacete (8175) | inland, continental climate | 1981–2010, 1991–2020 (series starts in 1983) |

The open-field airport, a few kilometres from the city, acts as the **baseline**: the extra
warming seen in the city on top of it is a measure of the urban heat island.

## Method

- Daily maximum, minimum and mean temperature from AEMET OpenData, cleaned in pandas
  (dates, missing values, decimal separators).
- For each 30-year period: mean annual cycle day by day, raw and smoothed with a 15-day
  moving average, plus superimposed comparisons of the periods.
- Monthly histograms (30-year and 5-year periods) to see how the whole distribution moves,
  not just the mean.
- Summary table of period means and total change per station and variable.

## Results

![Warming by station](reports/figures/warming_by_station.png)

| Change 1971–2000 → 1991–2020 | Alicante (urban) | Airport (baseline) | Difference |
|---|---|---|---|
| Minimum temperature | **+0.95 °C** | +0.48 °C | city ×2 |
| Maximum temperature | +0.45 °C | +0.30 °C | |
| Mean temperature | +0.70 °C | +0.39 °C | |

All period means are in [`reports/period_means.csv`](reports/period_means.csv).

- **Every station warmed** in every variable.
- **The city's nights warmed twice as fast as the airport's** (+0.95 vs +0.48 °C): the
  footprint of the urban heat island, which mainly keeps nights warm.
- **Inland Albacete** warmed as much as the coast between the last two periods (+0.37 °C in
  the mean), driven more by daytime maximums and with a wider seasonal range.
- Most of the change happens in spring and summer.

![Alicante urban station: minimum temperature by period](reports/figures/alicante_urban_tmin_by_period.png)

**What it means in practice:** adaptation should differ by place. In cities, heat-island
mitigation (green areas, reflective roofs) and attention to hot nights; inland, water
management and heat-wave alerts.

## Repository structure

```text
warming-three-sites/
├── scripts/
│   ├── analisis_maximas.py                         # maximum temperature, smoothed (15-day)
│   ├── analisis_max_sin_suavizar.py                # maximum temperature, raw + monthly histograms
│   ├── analisis_minimas.py                         # minimum temperature, smoothed
│   ├── analisis_minimas_sin_suavizar.py            # minimum temperature, raw
│   ├── analisis_temperaturas_medias_suavizadas.py  # mean temperature, smoothed
│   ├── analisis_temperaturas_medias_sin_suavizar.py# mean temperature, raw
│   └── analisis_temperaturas2.py                   # first version of the mean-temperature analysis
├── reports/
│   ├── AEMET_report_warming_three_stations.pdf
│   ├── period_means.csv
│   ├── make_summary_figure.py
│   └── figures/                                    # incl. monthly histograms for Alicante
├── data/README.md                                  # how to get the station data
└── requirements.txt
```

The scripts share a lot of code (loading, cleaning, plotting) because each variable was
analysed separately during the internship. A natural next step is to merge them into one
parameterised module; the [forecast-verification](https://github.com/Pablomb7/forecast-verification)
repository shows that kind of consolidation.

## Running it

```bash
git clone https://github.com/Pablomb7/warming-three-sites.git
cd warming-three-sites
pip install -r requirements.txt
STATION_DATA_DIR=data/Datos_Alicante python scripts/analisis_minimas.py
```

## Related

[alicante-climate-trends](https://github.com/Pablomb7/alicante-climate-trends): the same
question for the whole province on a 5 km grid, 1951–2020.

Author: [Pablo Micó Blesa](https://www.linkedin.com/in/pablo-mico-blesa/) ·
[portfolio](https://pablomb7.github.io). Code under MIT; the report and data belong to their
authors and providers.
