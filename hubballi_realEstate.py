import fiona
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon
import contextily as ctx # For adding basemaps to plots
from sklearn.preprocessing import MinMaxScaler # For normalizing scores
import warnings
import mapclassify
from matplotlib import colors, cm
import folium
from folium import plugins
from branca.colormap import LinearColormap
import json

# --- Configuration ---
file_path = 'data/OpenBuildings_Region_Export.geojson'
TARGET_CRS = 'EPSG:3857'  # Web Mercator (meters) - Good for visualization & area near equator
GRID_CELL_SIZE_METERS = 500  # Analyze in 500m x 500m cells
TOP_N_CELLS = 10 # Number of top investment cells to highlight

# --- Load Data ---
print("Loading GeoJSON using Fiona...")
try:
    with fiona.open(file_path, 'r') as src:
        features = [feature for feature in src]
    print(f"Successfully loaded {len(features)} features.")
except fiona.errors.DriverError as e:
    print(f"Error opening file with Fiona: {e}")
    print("Please ensure the file path is correct and the GeoJSON is valid.")
    exit()
except Exception as e:
    print(f"An unexpected error occurred during loading: {e}")
    exit()

if not features:
    print("No features found in the GeoJSON file.")
    exit()

# Convert features to GeoDataFrame
print("Converting to GeoDataFrame...")
gdf = gpd.GeoDataFrame.from_features(features)

# --- Data Preprocessing ---
print("Preprocessing data...")

# 1. Set initial CRS if missing (use source_crs if available, else assume WGS84)
if gdf.crs is None:
    print("Warning: CRS not found in GeoJSON or Fiona read. Assuming EPSG:4326 (WGS84).")
    gdf.set_crs(epsg=4326, inplace=True, allow_override=True) # Allow override if set_crs fails initially
elif gdf.crs.is_geographic:
     print(f"Original CRS is geographic ({gdf.crs.name}).")
     pass # Already geographic, proceed to projection
elif hasattr(gdf.crs, 'to_epsg') and gdf.crs.to_epsg() == int(TARGET_CRS.split(':')[1]):
     print(f"Data already in target CRS ({TARGET_CRS}).")
else:
    print(f"Data has a projected CRS ({gdf.crs.name or 'Unknown Projected'}), but re-projecting to target {TARGET_CRS}.")

# 2. Project to the target metric CRS if not already projected
if gdf.crs.name != TARGET_CRS and gdf.crs.to_string() != TARGET_CRS:
    print(f"Projecting to {TARGET_CRS}...")
    try:
        gdf = gdf.to_crs(TARGET_CRS)
        print(f"Projection successful. Current CRS: {gdf.crs.name}")
    except Exception as e:
        print(f"Error during projection: {e}")
        print("Proceeding with potentially inaccurate area calculations if projection failed.")
        # exit() # Optional: exit if projection is critical

# 3. Calculate Building Area
print("Calculating building areas...")
# Ensure geometry is valid before calculating area
gdf = gdf[gdf.geometry.is_valid]
gdf['area_sqm'] = gdf.geometry.area
# Filter out tiny areas that might be errors, adjust threshold as needed
min_sensible_area = 1.0 # e.g., 1 square meter
gdf = gdf[gdf['area_sqm'] > min_sensible_area]


# 4. Ensure 'confidence' column exists and handle potential non-numeric values
if 'confidence' not in gdf.columns:
    print("Warning: 'confidence' column not found. Setting default confidence to 0.5.")
    gdf['confidence'] = 0.5
else:
    # Attempt to convert confidence to numeric, coercing errors to NaN
    gdf['confidence'] = pd.to_numeric(gdf['confidence'], errors='coerce')
    # Fill any resulting NaN values (e.g., from non-numeric strings) with the mean or a default
    mean_confidence = gdf['confidence'].mean() # Calculate mean *before* filling NaNs
    # FIX: Correct way to handle fillna to avoid FutureWarning
    gdf['confidence'] = gdf['confidence'].fillna(mean_confidence)
    print(f"Confidence column processed. Mean confidence: {mean_confidence:.4f}")


print(f"Preprocessing complete. {len(gdf)} valid buildings remaining.")
if len(gdf) == 0:
    print("No valid buildings left after preprocessing. Exiting.")
    exit()

# --- Basic Summary Statistics ---
print("\n--- Basic Real Estate Scenario ---")
summary_df = pd.DataFrame({
    'Metric': [
        'Total Buildings',
        'Total Area (sqm)',
        'Average Area per Building (sqm)',
        'Median Area per Building (sqm)',
        'Max Area (sqm)',
        'Min Area (sqm)',
        'Average Confidence'
    ],
    'Value': [
        len(gdf),
        gdf['area_sqm'].sum(),
        gdf['area_sqm'].mean(),
        gdf['area_sqm'].median(),
        gdf['area_sqm'].max(),
        gdf['area_sqm'].min(),
        gdf['confidence'].mean() if 'confidence' in gdf.columns else 'N/A'
    ]
})
# Format values for better readability
summary_df['Value'] = summary_df['Value'].apply(lambda x: f"{x:,.2f}" if isinstance(x, (int, float)) else x)
print(summary_df.to_string(index=False))

# --- Visualization 1: Overall Distributions ---
print("\n--- Generating Distribution Plots ---")
# Suppress UserWarning about FixedFormatter from matplotlib if it appears
warnings.filterwarnings("ignore", message="FixedFormatter should only be used together with FixedLocator")

plt.style.use('seaborn-v0_8-whitegrid') # Use a clean style

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histogram of Building Areas (Log scale often useful for skewed data)
# Handle potential NaN/inf values in area if any step failed silently
valid_areas = gdf.loc[np.isfinite(gdf['area_sqm']), 'area_sqm']
axes[0].hist(valid_areas[valid_areas > 0], bins=50, color='skyblue', edgecolor='black')
axes[0].set_title('Distribution of Building Areas (sqm)')
axes[0].set_xlabel('Area (sqm)')
axes[0].set_ylabel('Number of Buildings')
# Decide on scale based on data range, log often good for area
if valid_areas.max() / valid_areas.median() > 100: # Heuristic for skewness
     axes[0].set_yscale('log')
     axes[0].set_title('Distribution of Building Areas (sqm) - Log Scale')


# Histogram of Confidence Scores
if 'confidence' in gdf.columns:
    valid_confidence = gdf.loc[np.isfinite(gdf['confidence']), 'confidence']
    axes[1].hist(valid_confidence, bins=20, color='lightcoral', edgecolor='black')
    axes[1].set_title('Distribution of Building Confidence Scores')
    axes[1].set_xlabel('Confidence Score')
    axes[1].set_ylabel('Number of Buildings')
else:
    axes[1].text(0.5, 0.5, 'Confidence data not available', ha='center', va='center')
    axes[1].set_title('Building Confidence Scores')

plt.tight_layout()
plt.show()
# Reset warning filter
warnings.resetwarnings()


# --- Grid-Based Analysis ---
print("\n--- Performing Grid-Based Analysis ---")

# 1. Create Grid
total_bounds = gdf.total_bounds # [minx, miny, maxx, maxy]
xmin, ymin, xmax, ymax = total_bounds

# Check if bounds are valid
if not all(np.isfinite(total_bounds)):
    print("Error: Invalid total bounds for the GeoDataFrame. Cannot create grid.")
    exit()
if xmin >= xmax or ymin >= ymax:
    print(f"Error: Invalid bounds dimensions (xmin={xmin}, ymin={ymin}, xmax={xmax}, ymax={ymax}). Cannot create grid.")
    exit()


# Calculate grid dimensions
width = xmax - xmin
height = ymax - ymin
# Ensure cols and rows are at least 1
cols = max(1, int(np.ceil(width / GRID_CELL_SIZE_METERS)))
rows = max(1, int(np.ceil(height / GRID_CELL_SIZE_METERS)))
print(f"Creating a {rows}x{cols} grid ({rows*cols} cells) with cell size {GRID_CELL_SIZE_METERS}m.")

grid_cells = []
cell_id_counter = 0 # Use a counter instead of relying on i,j for unique ID
for i in range(cols):
    for j in range(rows):
        cell_xmin = xmin + i * GRID_CELL_SIZE_METERS
        cell_ymin = ymin + j * GRID_CELL_SIZE_METERS
        cell_xmax = cell_xmin + GRID_CELL_SIZE_METERS
        cell_ymax = cell_ymin + GRID_CELL_SIZE_METERS
        # Create polygon for the cell
        poly = Polygon([(cell_xmin, cell_ymin), (cell_xmin, cell_ymax), (cell_xmax, cell_ymax), (cell_xmax, cell_ymin)])
        grid_cells.append({'id': cell_id_counter, 'geometry': poly})
        cell_id_counter += 1

if not grid_cells:
     print("Error: No grid cells were generated.")
     exit()

grid_gdf = gpd.GeoDataFrame(grid_cells, crs=TARGET_CRS)
grid_gdf['cell_area_sqm'] = grid_gdf.geometry.area # Should be constant GRID_CELL_SIZE_METERS^2


# 2. Spatial Join (Assign buildings to grid cells)
# Use representative point (centroid) to avoid double counting buildings on borders
try:
    gdf['centroid'] = gdf.geometry.representative_point()
except Exception as e:
    print(f"Warning: Could not calculate representative points reliably ({e}). Using centroids instead.")
    gdf['centroid'] = gdf.geometry.centroid

gdf_points = gdf.set_geometry('centroid') # Temporarily use centroid for join

print("Performing spatial join (buildings to grid)...")
# Ensure both GeoDataFrames have the same CRS before joining
if gdf_points.crs != grid_gdf.crs:
    print(f"Warning: CRS mismatch before sjoin. gdf_points: {gdf_points.crs}, grid_gdf: {grid_gdf.crs}. Attempting to align...")
    try:
        grid_gdf = grid_gdf.to_crs(gdf_points.crs)
    except Exception as e:
        print(f"Error: Failed to align CRS for spatial join: {e}")
        exit()

# Perform the join
joined_gdf = gpd.sjoin(gdf_points, grid_gdf, how='inner', predicate='within')
print(f"Spatial join complete. {len(joined_gdf)} building points assigned to grid cells.")
print("Columns in joined_gdf AFTER sjoin:", joined_gdf.columns) # DEBUG print

# Identify the grid ID column (handles potential name collision from sjoin)
if 'id_right' in joined_gdf.columns:
    grid_id_col = 'id_right'
    print(f"Detected column name collision during sjoin. Using '{grid_id_col}' from grid for grouping.")
elif 'id' in joined_gdf.columns:
     grid_id_col = 'id'
     print(f"Using grid id column: '{grid_id_col}' for grouping.")
else:
    # Check if 'id_left' exists, which might indicate original gdf had 'id' but no collision occurred (unlikely but possible)
    if 'id_left' in joined_gdf.columns and 'id' not in joined_gdf.columns:
         print("Warning: Original GeoDataFrame might have had 'id', now named 'id_left'. Cannot find grid 'id'.")
    raise KeyError("Critical Error: Could not find the grid identifier column ('id' or 'id_right') in joined_gdf after sjoin.")


# Drop temporary centroid geometry column, keep original building polygons
# Also drop index_right if it exists and isn't the grid_id_col we need
cols_to_drop = ['centroid']
if 'index_right' in joined_gdf.columns and 'index_right' != grid_id_col :
     cols_to_drop.append('index_right')
# If the original gdf had an 'id' (now maybe 'id_left'), drop that too if desired - CAREFUL not to drop needed grid id
if 'id_left' in joined_gdf.columns and grid_id_col == 'id_right': # Only drop 'id_left' if we are sure we are using 'id_right'
    cols_to_drop.append('id_left')


joined_gdf = joined_gdf.set_geometry('geometry') # Switch back to polygon geometry
joined_gdf = joined_gdf.drop(columns=cols_to_drop, errors='ignore') # Use errors='ignore' for robustness
print("Columns in joined_gdf BEFORE groupby:", joined_gdf.columns) # DEBUG print

# Check if joined_gdf is empty
if joined_gdf.empty:
    print("Warning: No buildings were successfully joined to the grid cells. Aggregation will yield empty results.")
    # Create an empty DataFrame with expected columns for grid_agg to allow merging later
    grid_agg = pd.DataFrame(columns=[
        grid_id_col, 'building_count', 'total_building_area_sqm',
        'avg_building_area_sqm', 'median_building_area_sqm', 'avg_confidence'
    ]).set_index(grid_id_col)
else:
    # 3. Aggregate Stats per Grid Cell
    print(f"Aggregating statistics per grid cell using column '{grid_id_col}'...")
    # Check if necessary columns exist before aggregation
    agg_cols = {'geometry': 'count', 'area_sqm': ['sum', 'mean', 'median']}
    if 'confidence' in joined_gdf.columns:
        agg_cols['confidence'] = 'mean'
    else:
         print("Confidence column not found for aggregation.")


    grid_agg_multi = joined_gdf.groupby(grid_id_col).agg(agg_cols)

    # Flatten MultiIndex columns (e.g., ('area_sqm', 'sum') -> 'area_sqm_sum')
    grid_agg_multi.columns = ['_'.join(col).strip('_') for col in grid_agg_multi.columns.values]

    # Rename columns to desired names
    rename_map = {
        'geometry_count': 'building_count',
        'area_sqm_sum': 'total_building_area_sqm',
        'area_sqm_mean': 'avg_building_area_sqm',
        'area_sqm_median': 'median_building_area_sqm',
    }
    if 'confidence_mean' in grid_agg_multi.columns:
         rename_map['confidence_mean'] = 'avg_confidence'

    grid_agg = grid_agg_multi.rename(columns=rename_map)


# Rename the index to 'id' so it matches grid_gdf for merging
grid_agg.index.name = 'id' # Rename the index itself
grid_agg = grid_agg.reset_index() # Now reset index to make 'id' a column


# 4. Merge aggregated stats back to the grid GeoDataFrame
print("Merging aggregated stats back to grid...")
grid_analysis_gdf = grid_gdf.merge(grid_agg, on='id', how='left')

# Fill NaN values for cells with no buildings (resulting from the left merge)
fill_values = {
    'building_count': 0,
    'total_building_area_sqm': 0,
    'avg_building_area_sqm': 0,
    'median_building_area_sqm': 0,
}
# Only fill avg_confidence if the column exists
if 'avg_confidence' in grid_analysis_gdf.columns:
    # Fill with 0 or global mean? Using 0 for cells with no buildings seems reasonable.
    fill_values['avg_confidence'] = 0
    # Or use: gdf['confidence'].mean() if you prefer average confidence for empty cells

grid_analysis_gdf.fillna(fill_values, inplace=True)

# Convert count to integer
grid_analysis_gdf['building_count'] = grid_analysis_gdf['building_count'].astype(int)


# 5. Calculate Densities (handle potential division by zero if cell_area_sqm is 0)
grid_analysis_gdf['building_density_per_sqkm'] = 0.0
grid_analysis_gdf['area_density_percent'] = 0.0

non_zero_area_mask = grid_analysis_gdf['cell_area_sqm'] > 0
grid_analysis_gdf.loc[non_zero_area_mask, 'building_density_per_sqkm'] = \
    (grid_analysis_gdf.loc[non_zero_area_mask, 'building_count'] / grid_analysis_gdf.loc[non_zero_area_mask, 'cell_area_sqm']) * 1_000_000
grid_analysis_gdf.loc[non_zero_area_mask, 'area_density_percent'] = \
    (grid_analysis_gdf.loc[non_zero_area_mask, 'total_building_area_sqm'] / grid_analysis_gdf.loc[non_zero_area_mask, 'cell_area_sqm']) * 100


# --- Investment Score Calculation ---
print("Calculating investment potential score...")

# Select features for scoring
features_to_scale = [
    'building_density_per_sqkm',
    'area_density_percent',
    'avg_building_area_sqm' # Include average size
]
if 'avg_confidence' in grid_analysis_gdf.columns:
    features_to_scale.append('avg_confidence')

# Check if columns exist before proceeding
existing_features_to_scale = [f for f in features_to_scale if f in grid_analysis_gdf.columns]
if not existing_features_to_scale:
     print("Error: None of the features selected for scaling exist in the grid analysis DataFrame. Cannot calculate score.")
     # Handle error appropriately, maybe skip scoring or exit
     grid_analysis_gdf['investment_score'] = 0 # Assign default score
else:
    # Avoid division by zero or issues with single-value columns during scaling
    valid_data = grid_analysis_gdf[existing_features_to_scale].copy()
    # Replace infinite values that might arise from division by zero
    valid_data.replace([np.inf, -np.inf], 0, inplace=True)
    # Fill any remaining NaNs (e.g., if fillna above missed something) with 0 before scaling
    valid_data.fillna(0, inplace=True)


    # Check if columns have variance before scaling
    scalable_features = []
    for col in existing_features_to_scale:
        if valid_data[col].nunique() > 1:
            scalable_features.append(col)
        else:
            print(f"Skipping scaling for '{col}' as it has no variance (all values are the same). Will use 0.5 for its normalized score.")
            # Assign a default normalized value directly
            grid_analysis_gdf[f'{col}_norm'] = 0.5


    # Apply Min-Max Scaling (0 to 1) only on columns with variance
    if scalable_features:
        scaler = MinMaxScaler()
        # Scale only the valid (non-constant) features
        scaled_data = scaler.fit_transform(valid_data[scalable_features])
        # Create a DataFrame with scaled values and correct index
        scaled_df = pd.DataFrame(scaled_data, columns=scalable_features, index=valid_data.index)

        # Merge scaled data back, ensuring index alignment
        for col in scalable_features:
            # Use .loc to assign safely based on index
            grid_analysis_gdf.loc[scaled_df.index, f'{col}_norm'] = scaled_df[col]

        # Handle potential NaNs introduced if indexes didn't perfectly align (though they should)
        for col in scalable_features:
            if grid_analysis_gdf[f'{col}_norm'].isnull().any():
                 print(f"Warning: NaNs found after merging scaled feature '{col}'. Filling with 0.5.")
                 grid_analysis_gdf[f'{col}_norm'].fillna(0.5, inplace=True)


    # Define weights for the score (ADJUST THESE BASED ON STRATEGY)
    weights = {
        'building_density_per_sqkm_norm': 0.3,
        'area_density_percent_norm': 0.3,
        'avg_confidence_norm': 0.2, # Only applied if confidence exists and was scaled
        'avg_building_area_sqm_norm': 0.2 # Lower weight for average size unless specific target
    }

    # Calculate score - ensuring normalized keys exist
    grid_analysis_gdf['investment_score'] = 0.0
    for feature_norm, weight in weights.items():
        base_feature = feature_norm.replace('_norm', '')
        # Check if the normalized column exists AND the base feature exists (to avoid adding weight if feature wasn't present at all)
        if feature_norm in grid_analysis_gdf.columns and base_feature in existing_features_to_scale:
             # Add weighted score, ensuring no NaNs in the normalized column
            grid_analysis_gdf['investment_score'] += grid_analysis_gdf[feature_norm].fillna(0.5) * weight # Fill potential NaNs with neutral 0.5 before multiplying
        else:
            print(f"Note: Normalized feature '{feature_norm}' not found or base feature missing. Skipping its contribution to score.")


# --- Identify Top Investment Areas ---
print(f"\n--- Top {TOP_N_CELLS} Potential Investment Areas ---")
# Sort and select top N, handle case where there are fewer cells than TOP_N_CELLS
top_cells = grid_analysis_gdf.sort_values(by='investment_score', ascending=False).head(TOP_N_CELLS)

print(top_cells[['id', 'building_count', 'total_building_area_sqm', 'avg_building_area_sqm', 'building_density_per_sqkm', 'area_density_percent', 'avg_confidence', 'investment_score']].round(2).to_string())

# Get the geometries of the top cells for highlighting
top_cell_geometries = top_cells.geometry if not top_cells.empty else gpd.GeoSeries()


# --- Visualization 2: Spatial Choropleth Maps ---
print("\n--- Generating Spatial Analysis Maps ---")

# Create output directory for saving plots
import os
output_dir = 'output_plots'
os.makedirs(output_dir, exist_ok=True)
print(f"Plots will be saved to: {output_dir}/")

# Define common plotting arguments
plot_args = {
    'figsize': (12, 10),
    'scheme': 'quantiles',
    'k': 5,
    'missing_kwds': {
        "color": "lightgrey",
        "hatch": "///",
        "label": "No data/low values",
    }
}
# Define legend keyword defaults separately for the colorbar
colorbar_kwds = {
    'shrink': 0.7,
    'orientation': 'vertical'
}

# Function to add basemap easily (Keep as is)
def add_basemap(ax, source=ctx.providers.CartoDB.Positron):
    try:
        ctx.add_basemap(ax, crs=grid_analysis_gdf.crs.to_string(), source=source, zoom='auto')
    except Exception as e:
        print(f"Warning: Could not add basemap. Proceeding without it. Error: {e}")


# --- REVISED Function to create plot with manual colorbar ---
def plot_choropleth_manual_legend(gdf, column, title, cmap, ax, scheme=None, k=5, cbar_kwds=None, missing_kwds=None, **plot_kwargs):
    """Helper function to plot choropleth and add colorbar manually."""
    if cbar_kwds is None: cbar_kwds = {}
    if missing_kwds is None: missing_kwds = {}

    # Extract colorbar title if present
    cbar_title = cbar_kwds.pop('title', None)

    # Get the figure associated with the provided axes
    fig = ax.get_figure()

    # Set figure size larger for better visibility
    fig.set_size_inches(15, 15)

    # --- Plotting Step ---
    if scheme:
        try:
            valid_data = gdf[column].replace([np.inf, -np.inf], np.nan).dropna()
            if valid_data.empty or valid_data.nunique() < 2:
                print(f"Warning: Not enough valid data in '{column}' for classification. Using linear scale.")
                mappable = gdf.plot(
                    column=column,
                    cmap=cmap,
                    ax=ax,
                    legend=False,
                    missing_kwds=missing_kwds,
                    alpha=0.7,  # Add some transparency
                    **plot_kwargs
                )
            else:
                mappable = gdf.plot(
                    column=column,
                    cmap=cmap,
                    ax=ax,
                    legend=False,
                    scheme=scheme,
                    k=k,
                    missing_kwds=missing_kwds,
                    alpha=0.7,  # Add some transparency
                    **plot_kwargs
                )
        except Exception as e:
            print(f"Warning: Classification failed for '{column}'. Using linear scale. Error: {e}")
            mappable = gdf.plot(
                column=column,
                cmap=cmap,
                ax=ax,
                legend=False,
                missing_kwds=missing_kwds,
                alpha=0.7,  # Add some transparency
                **plot_kwargs
            )
    else:
        mappable = gdf.plot(
            column=column,
            cmap=cmap,
            ax=ax,
            legend=False,
            missing_kwds=missing_kwds,
            alpha=0.7,  # Add some transparency
            **plot_kwargs
        )

    # Add basemap
    try:
        ctx.add_basemap(
            ax,
            source=ctx.providers.CartoDB.Positron,  # or try other providers like OpenStreetMap.Mapnik
            zoom=13  # Adjust zoom level as needed
        )
    except Exception as e:
        print(f"Warning: Could not add basemap. Error: {e}")

    # Improve axes appearance
    ax.set_title(title, pad=20, fontsize=14, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.tick_params(axis='both', labelsize=10)

    # Get the correct mappable object for the colorbar
    if len(ax.collections) > 0:
        mappable = ax.collections[-1]
    else:
        print(f"Warning: No mappable found for column '{column}'")
        return None

    # Add colorbar with improved styling
    cbar = fig.colorbar(mappable, ax=ax, **cbar_kwds)
    if cbar_title:
        cbar.set_label(cbar_title, fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    # Adjust layout to prevent overlapping
    plt.tight_layout()

    return mappable


# --- Create a combined figure with all plots ---
print("Generating combined visualization of all maps...")

# Determine how many plots we'll have (5 or 6 depending on confidence data)
has_confidence = 'avg_confidence' in grid_analysis_gdf.columns
num_plots = 6 if has_confidence else 5

# Create a figure with subplots arranged in a grid
if num_plots == 6:
    fig_combined, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()  # Flatten to make indexing easier
else:
    fig_combined, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()  # Flatten to make indexing easier
    # Hide the last subplot if we only have 5 plots
    axes[5].set_visible(False)

# Store all individual figures for saving
all_figures = []

# Map 1: Building Count per Cell
print("Generating Map 1: Building Count...")
fig1, ax1 = plt.subplots(1, 1, figsize=plot_args['figsize'])
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'building_count', 'Building Count per Grid Cell', 'viridis', ax1,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={'title': 'Number of Buildings\n(per Cell)'},
    missing_kwds=plot_args['missing_kwds']
)
# Save the figure
fig1.savefig(f"{output_dir}/01_building_count.png", dpi=300, bbox_inches='tight')
all_figures.append(fig1)

# Also add to the combined plot
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'building_count', 'Building Count per Grid Cell', 'viridis', axes[0],
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Number of Buildings\n(per Cell)', 'shrink': 0.6},
    missing_kwds=plot_args['missing_kwds']
)

# Map 2: Total Building Area per Cell
print("Generating Map 2: Total Area...")
fig2, ax2 = plt.subplots(1, 1, figsize=plot_args['figsize'])
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'total_building_area_sqm', 'Total Building Area (sqm) per Grid Cell', 'magma', ax2,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Total Building Area (sqm)\n(per Cell)'},
    missing_kwds=plot_args['missing_kwds']
)
# Save the figure
fig2.savefig(f"{output_dir}/02_total_building_area.png", dpi=300, bbox_inches='tight')
all_figures.append(fig2)

# Also add to the combined plot
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'total_building_area_sqm', 'Total Building Area (sqm) per Grid Cell', 'magma', axes[1],
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Total Building Area (sqm)\n(per Cell)', 'shrink': 0.6},
    missing_kwds=plot_args['missing_kwds']
)

# Map 3: Building Density per Cell
print("Generating Map 3: Building Density...")
fig3, ax3 = plt.subplots(1, 1, figsize=plot_args['figsize'])
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'building_density_per_sqkm', 'Building Density per Grid Cell', 'plasma', ax3,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Buildings per sqkm'},
    missing_kwds=plot_args['missing_kwds']
)
# Save the figure
fig3.savefig(f"{output_dir}/03_building_density.png", dpi=300, bbox_inches='tight')
all_figures.append(fig3)

# Also add to the combined plot
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'building_density_per_sqkm', 'Building Density per Grid Cell', 'plasma', axes[2],
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Buildings per sqkm', 'shrink': 0.6},
    missing_kwds=plot_args['missing_kwds']
)

# Map 4: Area Density (Coverage) per Cell
print("Generating Map 4: Area Density...")
fig4, ax4 = plt.subplots(1, 1, figsize=plot_args['figsize'])
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'area_density_percent', 'Building Area Coverage (%) per Grid Cell', 'cividis', ax4,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Building Area Coverage (%)'},
    missing_kwds=plot_args['missing_kwds']
)
# Save the figure
fig4.savefig(f"{output_dir}/04_area_density.png", dpi=300, bbox_inches='tight')
all_figures.append(fig4)

# Also add to the combined plot
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'area_density_percent', 'Building Area Coverage (%) per Grid Cell', 'cividis', axes[3],
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Building Area Coverage (%)', 'shrink': 0.6},
    missing_kwds=plot_args['missing_kwds']
)

# Map 5: Average Confidence per Cell
if 'avg_confidence' in grid_analysis_gdf.columns:
    print("Generating Map 5: Average Confidence...")
    fig5, ax5 = plt.subplots(1, 1, figsize=plot_args['figsize'])
    # Decide scheme based on unique values
    use_scheme = plot_args['scheme'] if grid_analysis_gdf['avg_confidence'].nunique() >= plot_args['k'] else None
    plot_choropleth_manual_legend(
        grid_analysis_gdf, 'avg_confidence', 'Average Building Confidence per Grid Cell', 'coolwarm', ax5,
        scheme=use_scheme, k=plot_args['k'],
        # Pass vmin/vmax if NOT using scheme for better linear scale control
        vmin=grid_analysis_gdf['avg_confidence'].min() if not use_scheme else None,
        vmax=grid_analysis_gdf['avg_confidence'].max() if not use_scheme else None,
        cbar_kwds={**colorbar_kwds, 'title': 'Average Confidence Score'},
        missing_kwds=plot_args['missing_kwds']
    )
    # Save the figure
    fig5.savefig(f"{output_dir}/05_avg_confidence.png", dpi=300, bbox_inches='tight')
    all_figures.append(fig5)

    # Also add to the combined plot
    plot_choropleth_manual_legend(
        grid_analysis_gdf, 'avg_confidence', 'Average Building Confidence per Grid Cell', 'coolwarm', axes[4],
        scheme=use_scheme, k=plot_args['k'],
        # Pass vmin/vmax if NOT using scheme for better linear scale control
        vmin=grid_analysis_gdf['avg_confidence'].min() if not use_scheme else None,
        vmax=grid_analysis_gdf['avg_confidence'].max() if not use_scheme else None,
        cbar_kwds={**colorbar_kwds, 'title': 'Average Confidence Score', 'shrink': 0.6},
        missing_kwds=plot_args['missing_kwds']
    )

# Map 6: Investment Potential Score
print("Generating Map 6: Investment Score...")
fig6, ax6 = plt.subplots(1, 1, figsize=plot_args['figsize'])
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'investment_score', f'Investment Potential Score and Top {TOP_N_CELLS} Areas', 'RdYlGn', ax6,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Investment Potential Score'},
    missing_kwds=plot_args['missing_kwds']
)

# Highlight the top N cells (plot on top of the choropleth)
if not top_cell_geometries.empty:
     if top_cell_geometries.crs != grid_analysis_gdf.crs:
          top_cell_geometries = top_cell_geometries.to_crs(grid_analysis_gdf.crs)
     top_cell_geometries.plot(ax=ax6, facecolor='none', edgecolor='blue', linewidth=2, label=f'Top {TOP_N_CELLS} Cells')

     # Add a separate legend for the highlight line using ax.legend()
     from matplotlib.lines import Line2D
     highlight_handle = Line2D([0], [0], color='blue', lw=2, label=f'Top {TOP_N_CELLS} Cells')
     ax6.legend(handles=[highlight_handle], loc='best') # Standard legend for the line

# Save the figure
fig6.savefig(f"{output_dir}/06_investment_score.png", dpi=300, bbox_inches='tight')
all_figures.append(fig6)

# Also add to the combined plot - this will be in position 5 (index 4) if no confidence, or position 6 (index 5) if confidence exists
target_ax = axes[5] if has_confidence else axes[4]
plot_choropleth_manual_legend(
    grid_analysis_gdf, 'investment_score', f'Investment Potential Score and Top {TOP_N_CELLS} Areas', 'RdYlGn', target_ax,
    scheme=plot_args['scheme'], k=plot_args['k'],
    cbar_kwds={**colorbar_kwds, 'title': 'Investment Potential Score', 'shrink': 0.6},
    missing_kwds=plot_args['missing_kwds']
)

# Highlight the top N cells in the combined plot too
if not top_cell_geometries.empty:
    top_cell_geometries.plot(ax=target_ax, facecolor='none', edgecolor='blue', linewidth=2, label=f'Top {TOP_N_CELLS} Cells')
    highlight_handle = Line2D([0], [0], color='blue', lw=2, label=f'Top {TOP_N_CELLS} Cells')
    target_ax.legend(handles=[highlight_handle], loc='best')

# Save the combined figure
fig_combined.tight_layout(pad=3.0)
fig_combined.savefig(f"{output_dir}/00_combined_analysis.png", dpi=300, bbox_inches='tight')
print(f"Combined visualization saved to {output_dir}/00_combined_analysis.png")

# Display all figures
print("Displaying all plots...")
plt.figure(fig_combined.number)  # Focus on the combined figure first
plt.show()

# Close all figures to free memory
for fig in all_figures:
    plt.close(fig)
plt.close(fig_combined)

# --- Visualization 3: Focus on Top Areas ---
print(f"\n--- Visualizing Buildings within Top {TOP_N_CELLS} Cells ---")

# Create a figure to show buildings within top investment areas
if not top_cells.empty and not gdf.empty:
    print(f"Creating detailed visualization of buildings in top {TOP_N_CELLS} investment areas...")

    # Create a new figure
    fig_top_areas, ax_top = plt.subplots(1, 1, figsize=(14, 12))

    # Plot the grid cells as background
    grid_analysis_gdf.plot(
        column='investment_score',
        cmap='Greys',
        alpha=0.3,
        ax=ax_top,
        legend=False
    )

    # Highlight the top cells
    top_cells.plot(
        ax=ax_top,
        facecolor='none',
        edgecolor='blue',
        linewidth=2,
        label=f'Top {TOP_N_CELLS} Investment Areas'
    )

    # Find buildings within the top cells
    try:
        # Create a spatial index for faster intersection
        top_cells_union = top_cells.unary_union

        # Filter buildings that intersect with top cells
        buildings_in_top_areas = gdf[gdf.geometry.intersects(top_cells_union)]

        # Plot the buildings colored by area
        if not buildings_in_top_areas.empty:
            buildings_in_top_areas.plot(
                column='area_sqm',
                cmap='hot_r',
                ax=ax_top,
                legend=True,
                legend_kwds={
                    'label': 'Building Area (sqm)',
                    'orientation': 'vertical',
                    'shrink': 0.7
                }
            )
            print(f"Found {len(buildings_in_top_areas)} buildings in top investment areas")
        else:
            print("No buildings found in top investment areas")

    except Exception as e:
        print(f"Error while finding buildings in top areas: {e}")

    # Add basemap
    add_basemap(ax_top)

    # Add title and legend
    ax_top.set_title(f'Buildings in Top {TOP_N_CELLS} Investment Areas', fontsize=14)

    # Add a legend for the top cells
    from matplotlib.lines import Line2D
    highlight_handle = Line2D([0], [0], color='blue', lw=2, label=f'Top {TOP_N_CELLS} Investment Areas')
    handles, labels = ax_top.get_legend_handles_labels()
    handles.append(highlight_handle)
    labels.append(f'Top {TOP_N_CELLS} Investment Areas')
    ax_top.legend(handles=handles, labels=labels, loc='best')

    # Save the figure
    fig_top_areas.tight_layout()
    fig_top_areas.savefig(f"{output_dir}/07_buildings_in_top_areas.png", dpi=300, bbox_inches='tight')
    print(f"Detailed visualization saved to {output_dir}/07_buildings_in_top_areas.png")

    # Show the figure
    plt.figure(fig_top_areas.number)
    plt.show()

    # Close the figure
    plt.close(fig_top_areas)
else:
    print("Cannot create detailed visualization: No top cells or buildings data available")

print("\nAll visualizations complete. Check the output directory for saved images.")

# Define the create_interactive_map function that was missing
def create_interactive_map(gdf, column, title, colormap='YlOrRd', center=None, zoom_start=13):
    """Create an interactive folium map for a GeoDataFrame with a choropleth layer."""
    # Default center if not provided
    if center is None:
        center = [gdf.geometry.centroid.y.mean(), gdf.geometry.centroid.x.mean()]

    # Create map
    m = folium.Map(location=center, zoom_start=zoom_start, tiles='cartodbpositron', control_scale=True)

    # Create color scale
    values = gdf[column].values
    vmin = values.min()
    vmax = values.max()

    # Create colormap - use predefined colormaps from branca
    if colormap == 'YlOrRd':
        colors = ['#ffffcc', '#ffeda0', '#fed976', '#feb24c', '#fd8d3c', '#fc4e2a', '#e31a1c', '#b10026']
    elif colormap == 'RdPu':
        colors = ['#fff7f3', '#fde0dd', '#fcc5c0', '#fa9fb5', '#f768a1', '#dd3497', '#ae017e', '#7a0177']
    elif colormap == 'YlOrBr':
        colors = ['#ffffe5', '#fff7bc', '#fee391', '#fec44f', '#fe9929', '#ec7014', '#cc4c02', '#8c2d04']
    elif colormap == 'PuBu':
        colors = ['#fff7fb', '#ece7f2', '#d0d1e6', '#a6bddb', '#74a9cf', '#3690c0', '#0570b0', '#034e7b']
    elif colormap == 'RdYlBu':
        colors = ['#a50026', '#d73027', '#f46d43', '#fdae61', '#fee090', '#e0f3f8', '#abd9e9', '#74add1', '#4575b4', '#313695']
    elif colormap == 'RdYlGn':
        colors = ['#a50026', '#d73027', '#f46d43', '#fdae61', '#fee08b', '#d9ef8b', '#a6d96a', '#66bd63', '#1a9850', '#006837']
    else:
        # Default to a simple red gradient if colormap not recognized
        colors = ['#fee5d9', '#fcbba1', '#fc9272', '#fb6a4a', '#ef3b2c', '#cb181d', '#99000d']

    # Create colormap with the selected colors
    cm = LinearColormap(colors=colors, vmin=vmin, vmax=vmax, caption=title)

    # Add GeoJSON layer
    folium.GeoJson(
        json.loads(gdf.to_json()),
        name=title,
        style_function=lambda feature: {
            'fillColor': cm(feature['properties'][column]),
            'color': 'black',
            'weight': 1,
            'fillOpacity': 0.7
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[column],
            aliases=[title],
            style=("background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;")
        )
    ).add_to(m)

    # Add colormap to map
    cm.add_to(m)

    # Add fullscreen option
    plugins.Fullscreen().add_to(m)

    return m

# Create individual maps for each metric
metrics = {
    'building_count': ('Building Count', 'YlOrRd'),
    'total_building_area_sqm': ('Total Building Area (sqm)', 'RdPu'),  # Fixed column name
    'building_density_per_sqkm': ('Building Density', 'YlOrBr'),
    'area_density_percent': ('Building Area Coverage (%)', 'PuBu'),
    'avg_confidence': ('Average Confidence', 'RdYlBu'),
    'investment_score': ('Investment Potential Score', 'RdYlGn')
}

# Calculate center point for consistent view
center_point = [
    grid_analysis_gdf.geometry.centroid.y.mean(),
    grid_analysis_gdf.geometry.centroid.x.mean()
]

# Create and save maps
for column, (title, cmap) in metrics.items():
    if column in grid_analysis_gdf.columns:
        print(f"Creating map for {title}...")
        m = create_interactive_map(
            grid_analysis_gdf,
            column,
            title,
            colormap=cmap,
            center=center_point
        )
        # Save the map
        output_file = f"{output_dir}/{column}_interactive.html"
        m.save(output_file)
        print(f"Saved interactive map to {output_file}")

# Create a combined map with all layers
print("Creating combined interactive map...")
m_combined = folium.Map(
    location=center_point,
    zoom_start=13,
    tiles='cartodbpositron',
    control_scale=True
)

# Add each metric as a separate layer
for column, (title, cmap) in metrics.items():
    if column in grid_analysis_gdf.columns:
        # Create color scale
        values = grid_analysis_gdf[column].values

        # Define colors based on colormap name (same as in create_interactive_map function)
        if cmap == 'YlOrRd':
            colors = ['#ffffcc', '#ffeda0', '#fed976', '#feb24c', '#fd8d3c', '#fc4e2a', '#e31a1c', '#b10026']
        elif cmap == 'RdPu':
            colors = ['#fff7f3', '#fde0dd', '#fcc5c0', '#fa9fb5', '#f768a1', '#dd3497', '#ae017e', '#7a0177']
        elif cmap == 'YlOrBr':
            colors = ['#ffffe5', '#fff7bc', '#fee391', '#fec44f', '#fe9929', '#ec7014', '#cc4c02', '#8c2d04']
        elif cmap == 'PuBu':
            colors = ['#fff7fb', '#ece7f2', '#d0d1e6', '#a6bddb', '#74a9cf', '#3690c0', '#0570b0', '#034e7b']
        elif cmap == 'RdYlBu':
            colors = ['#a50026', '#d73027', '#f46d43', '#fdae61', '#fee090', '#e0f3f8', '#abd9e9', '#74add1', '#4575b4', '#313695']
        elif cmap == 'RdYlGn':
            colors = ['#a50026', '#d73027', '#f46d43', '#fdae61', '#fee08b', '#d9ef8b', '#a6d96a', '#66bd63', '#1a9850', '#006837']
        else:
            # Default to a simple red gradient if colormap not recognized
            colors = ['#fee5d9', '#fcbba1', '#fc9272', '#fb6a4a', '#ef3b2c', '#cb181d', '#99000d']

        colormap = LinearColormap(
            colors=colors,
            vmin=values.min(),
            vmax=values.max(),
            caption=title
        )

        # Add layer
        layer = folium.GeoJson(
            json.loads(grid_analysis_gdf.to_json()),
            name=title,
            style_function=lambda feature, col=column, cm=colormap: {
                'fillColor': cm(feature['properties'][col]),
                'color': 'black',
                'weight': 1,
                'fillOpacity': 0.7
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[column],
                aliases=[title],
                style=("background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;")
            )
        ).add_to(m_combined)

        # Add colormap
        colormap.add_to(m_combined)

# Add layer control and fullscreen option
folium.LayerControl().add_to(m_combined)
plugins.Fullscreen().add_to(m_combined)

# Save combined map
combined_output = f"{output_dir}/combined_interactive.html"
m_combined.save(combined_output)
print(f"Saved combined interactive map to {combined_output}")

print("\nAll interactive maps have been created. Open the HTML files in a web browser to view them.")
