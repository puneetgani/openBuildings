# Hubballi Open Buildings analysis

A Python analysis of building footprints in and around Hubballi (Hubli), India, using a regional export from [Google Open Buildings](https://sites.research.google/open-buildings/). The script grids the area, scores cells on building count, area, density, and average confidence, and writes static maps plus interactive Folium HTML to `output_plots/`.

## What’s included

- `hubballi_realEstate.py` — the analysis
- `output_plots/` — maps and interactive HTML from a previous run
- `data/` — put your GeoJSON export here (not committed; these files are large)

## Run it

1. Download or export a region GeoJSON and save it as `data/OpenBuildings_Region_Export.geojson`.
2. Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install fiona geopandas pandas matplotlib numpy shapely contextily scikit-learn mapclassify folium branca
python hubballi_realEstate.py
```

Generated figures are written to `output_plots/`.
