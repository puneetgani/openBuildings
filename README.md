# Hubballi Open Buildings analysis

[![Python](https://img.shields.io/badge/python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)

Grid-based analysis of building footprints around Hubballi (Hubli), India, using a regional export from Google Open Buildings.

## Overview

`hubballi_realEstate.py` loads a GeoJSON of building polygons, projects them to Web Mercator (EPSG:3857), and aggregates them into 500 m cells. Each cell is scored on building count, total area, density, and average confidence (normalized with scikit-learn’s `MinMaxScaler`). The script writes static maps and Folium HTML to `output_plots/`. Plots from a previous run are already in the repo.

## Features

- Fiona / GeoPandas ingest of an Open Buildings region export
- 500 m grid with the top 10 cells highlighted (`TOP_N_CELLS = 10`)
- Combined and per-metric PNG maps, plus interactive HTML layers
- Contextily basemaps on the static plots

## Tech stack

Python, Fiona, GeoPandas, pandas, shapely, matplotlib, contextily, scikit-learn, mapclassify, Folium, branca, NumPy.

## Project structure

```
.
├── hubballi_realEstate.py
├── data/.gitkeep            # place the GeoJSON here
└── output_plots/            # PNGs and interactive HTML from a prior run
```

## Setup

**Prerequisites:** Python 3 with pip, and a regional GeoJSON export from [Google Open Buildings](https://sites.research.google/open-buildings/).

```bash
git clone https://github.com/puneetgani/openBuildings.git
cd openBuildings
python -m venv .venv
source .venv/bin/activate
pip install fiona geopandas pandas matplotlib numpy shapely contextily scikit-learn mapclassify folium branca
```

No API keys are required. Save the export as:

```
data/OpenBuildings_Region_Export.geojson
```

That file is gitignored and is not in the repository.

## Usage

```bash
python hubballi_realEstate.py
```

Output goes to `output_plots/` (`output_dir` in the script).

## Data & models

The Open Buildings GeoJSON is not included (it is typically large). Download or export a region and place it at `data/OpenBuildings_Region_Export.geojson`. Generated plots in `output_plots/` are included so you can inspect results without re-running the script.


Created by [Puneet Gani](https://github.com/puneetgani).
