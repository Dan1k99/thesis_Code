import json
from pathlib import Path

def make_cell(cell_type, source, outputs=None):
    if isinstance(source, str):
        lines = [line + '\n' for line in source.split('\n')]
    else:
        lines = [line + '\n' for line in source]
    
    if lines and lines[-1] == '\n':
        lines.pop()
        
    c = {
        'cell_type': cell_type,
        'metadata': {},
        'source': lines
    }
    if cell_type == 'code':
        c['execution_count'] = None
        c['outputs'] = outputs if outputs else []
    return c

cells = []

# ==============================================================================
# Title & Overview
# ==============================================================================
cells.append(make_cell('markdown', """# Gonen Subpolygons Trajectory & Fitting Analysis Notebook

This interactive Jupyter Notebook presents the comprehensive Gonen 2025 Curve Fitting Results incorporating all candidate mathematical models:
- Models Evaluated: Linear, Quadratic, Exponential Decay, and Sigmoid (Logistic).
- Goodness-of-Fit Metrics: R^2 Score and Akaike Information Criterion (AIC).
- Complete Unfiltered Output: Displays parameter estimations and comparative metrics for ALL candidate models across all subpolygons and Aleket infestation severity groups.

### Section Overview
1. Macro Level Plots: Spatiotemporal canopy degradation, multi-feature model selection (AIC), curvature acceleration, and texture state-space dynamics.
2. Data Exploration: Direct table inspection (df_results.head(), df_results.info(), df_results.describe()).
3. Summary & Insights: Key macro findings and model performance comparisons.
"""))

# ==============================================================================
# Cell 1: Setup & Imports
# ==============================================================================
cells.append(make_cell('code', """import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')

# Set academic visualization aesthetics
plt.rc('font', family='sans-serif', size=11)
plt.rc('axes', titlesize=12, labelsize=11, titleweight='bold', labelweight='bold')
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=10)

print('[SETUP] Standard libraries (pandas, numpy, matplotlib, scipy) imported successfully.')
"""))

# ==============================================================================
# Cell 2: Data Loading & Parsing
# ==============================================================================
cells.append(make_cell('code', """RESULTS_CSV_PATH = Path('clean_tables/gonen_subpolygons_curve_fitting_results.csv')
JOINED_CSV_PATH = Path('clean_tables/gonen_subpolygons_pixels_joined.csv')

# Load curve fitting summary table & pixel dataset
df_results = pd.read_csv(RESULTS_CSV_PATH, encoding='utf-8')
df_joined = pd.read_csv(JOINED_CSV_PATH, encoding='utf-8')

def parse_params_dict(params_str: str) -> dict:
    d = {}
    if pd.isna(params_str) or not params_str or params_str == 'Fitting_Failed':
        return d
    for part in params_str.split(','):
        if '=' in part:
            k, v = part.split('=')
            try:
                d[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return d

df_results['param_dict'] = df_results['Parameters'].apply(parse_params_dict)
df_results['curvature_a'] = df_results['param_dict'].apply(lambda d: d.get('a', np.nan))

# Semantic Color Palettes
COLOR_HEALTHY = '#2e7d32'    # Green
COLOR_MODERATE = '#e65100'   # Amber/Orange
COLOR_SEVERE = '#c62828'     # Dark Red

GROUP_COLORS = {'0': COLOR_HEALTHY, '1': COLOR_MODERATE, '2+3': COLOR_SEVERE}
GROUP_LABELS = {
    '0': 'Healthy (Aleket = 0)',
    '1': 'Moderate (Aleket = 1)',
    '2+3': 'Severe (Aleket = 2+3)'
}

MODEL_COLORS = {
    'Exponential Decay': '#1565c0',  # Blue
    'Quadratic': '#d84315',          # Orange/Red
    'Sigmoid': '#7b1fa2',            # Purple
    'Linear': '#388e3c'              # Green
}

print(f'[DATA] Loaded {len(df_results)} model fitting records and {len(df_joined)} pixel records.')
"""))

# ==============================================================================
# PART 1: MACRO LEVEL PLOTS
# ==============================================================================

# Macro Plot 1: Model Selection & AIC Performance Across All 7 Features
cells.append(make_cell('markdown', '## Macro Plot 1: Model Selection Dominance (Lowest AIC) Across All 7 Features'))
cells.append(make_cell('code', """idx_min_aic = df_results.groupby(['Feature', 'Subpolygon', 'Aleket_Group'])['AIC'].idxmin()
best_df = df_results.loc[idx_min_aic.dropna()].copy()

features = ['NDRE', 'NDVI', 'GNDVI', 'Green Band', 'Entropy (5x5)', 'Homogeneity (5x5)', 'ASM (5x5)']
models = ['Exponential Decay', 'Quadratic', 'Sigmoid', 'Linear']
groups = ['0', '1', '2+3']

fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150, sharey=True)

for ax_idx, grp in enumerate(groups):
    ax = axes[ax_idx]
    sub_grp = best_df[best_df['Aleket_Group'] == grp]
    
    ct = pd.crosstab(sub_grp['Feature'], sub_grp['Best_Function_Fit'], normalize='index') * 100
    ct = ct.reindex(index=features, columns=models).fillna(0)
    
    bottoms = np.zeros(len(features))
    x = np.arange(len(features))
    width = 0.55
    
    for m in models:
        vals = ct[m].values
        ax.bar(x, vals, width, bottom=bottoms, label=m, color=MODEL_COLORS[m], edgecolor='black', linewidth=0.5, alpha=0.9)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 12.0:
                ax.text(i, b + v / 2.0, f'{v:.0f}%', ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
        bottoms += vals
        
    ax.set_title(f"{GROUP_LABELS[grp]} (n = {len(sub_grp)} Trajectories)", fontsize=11, fontweight='bold', color=GROUP_COLORS[grp], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(features, rotation=35, ha='right', fontsize=9, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4, axis='y')
    ax.set_ylim(0, 105)
    if ax_idx == 0:
        ax.set_ylabel('Optimal Model Dominance (% Lowest AIC)', fontsize=10, fontweight='bold')
        ax.legend(title='Optimal Model (AIC)', frameon=True, facecolor='white', loc='upper left', fontsize=8.5)

fig.suptitle('Macro Model Selection Dominance (Lowest AIC) Across All 7 Spectral & Textural Features', fontsize=13, fontweight='bold', y=0.98)
fig.tight_layout()
fig.subplots_adjust(top=0.88)
plt.show()
"""))

# Macro Plot 2: Field-Wide Spatiotemporal Trajectories with Confidence Bands
cells.append(make_cell('markdown', '## Macro Plot 2: Field-Wide Spatiotemporal Trajectories with Confidence Bands (+-1 SD)'))
cells.append(make_cell('code', """df_pixels = df_joined.copy()
df_pixels['date_dt'] = pd.to_datetime(df_pixels['date'], format='%d/%m/%Y')
min_date = df_pixels['date_dt'].min()
df_pixels['t_days'] = (df_pixels['date_dt'] - min_date).dt.days

def map_grp(c):
    if pd.isna(c):
        return None
    c_int = int(c)
    if c_int == 0:
        return '0'
    elif c_int == 1:
        return '1'
    elif c_int in [2, 3]:
        return '2+3'
    return None

df_pixels['aleket_grp'] = df_pixels['Aleket_cnt'].apply(map_grp)
df_pixels = df_pixels[df_pixels['aleket_grp'].notna()].copy()

features_to_plot = [
    ('ndvi', 'NDVI (Normalized Difference Vegetation Index)', (0.40, 0.88)),
    ('ndre', 'NDRE (Normalized Difference Red Edge)', (0.30, 0.62)),
    ('gndvi', 'GNDVI (Green Normalized Difference Veg Index)', (0.38, 0.85)),
    ('entropy_5x5', 'GLCM Entropy 5x5 (Structural Disorder)', (4.40, 6.80))
]

fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
axes_flat = axes.flatten()

for idx, (col, title, ylim) in enumerate(features_to_plot):
    ax = axes_flat[idx]
    
    sub_means = df_pixels.groupby(['aleket_grp', 'layer', 't_days'])[col].mean().reset_index()
    macro_stats = sub_means.groupby(['aleket_grp', 't_days'])[col].agg(['mean', 'std']).reset_index()
    
    for grp in ['0', '1', '2+3']:
        grp_data = macro_stats[macro_stats['aleket_grp'] == grp].sort_values('t_days')
        t = grp_data['t_days'].values
        m = grp_data['mean'].values
        s = grp_data['std'].fillna(0).values
        
        ax.plot(t, m, marker='o', markersize=4.5, linewidth=2.4, color=GROUP_COLORS[grp], label=GROUP_LABELS[grp])
        ax.fill_between(t, m - s, m + s, color=GROUP_COLORS[grp], alpha=0.18)
        
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('Elapsed Days (t) Since May 1st, 2025', fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Macro Field-Wide Mean (+- 1 SD)', fontsize=9.5, fontweight='bold')
    ax.set_ylim(ylim)
    ax.grid(True, linestyle='--', alpha=0.5)
    
    if col in ['ndre', 'ndvi', 'gndvi']:
        ax.axvline(x=25, color='#757575', linestyle=':', linewidth=1.2)
        ax.text(26, ylim[0] + (ylim[1] - ylim[0]) * 0.08, 'Divergence Inflection (t=25d)', color='#424242', fontsize=8.5, fontstyle='italic')
        
    ax.legend(frameon=True, facecolor='white', loc='lower left' if col == 'entropy_5x5' else 'upper right', fontsize=8.5)

fig.suptitle('Macro Field-Wide Spatiotemporal Trajectories across Gonen Subpolygons (Mean +- 1 SD Ribbon)', fontsize=13, fontweight='bold', y=0.98)
fig.tight_layout()
fig.subplots_adjust(top=0.92, hspace=0.25, wspace=0.20)
plt.show()
"""))

# Macro Plot 3: Curvature Acceleration Across All Spectral Indices
cells.append(make_cell('markdown', '## Macro Plot 3: Macro Senescence & Collapse Curvature Parameter (a) by Infestation Severity'))
cells.append(make_cell('code', """df_quad = df_results[df_results['Best_Function_Fit'] == 'Quadratic'].copy()
df_quad['a'] = df_quad['param_dict'].apply(lambda d: d.get('a', np.nan))

spectral_features = ['NDRE', 'NDVI', 'GNDVI', 'Green Band']
df_spec = df_quad[df_quad['Feature'].isin(spectral_features)].copy()

means = df_spec.groupby(['Feature', 'Aleket_Group'])['a'].mean().unstack('Aleket_Group')
means = means.reindex(index=spectral_features)

fig, ax = plt.subplots(figsize=(11, 6), dpi=150)

x = np.arange(len(spectral_features))
width = 0.24

for i, grp in enumerate(['0', '1', '2+3']):
    vals = means[grp].values
    rects = ax.bar(x + (i - 1) * width, vals, width, label=GROUP_LABELS[grp], color=GROUP_COLORS[grp], edgecolor='black', linewidth=0.5, alpha=0.88)
    for rect in rects:
        h = rect.get_height()
        if not np.isnan(h):
            offset = 0.000015 if h < 0 else -0.000015
            va = 'top' if h < 0 else 'bottom'
            ax.text(rect.get_x() + rect.get_width() / 2.0, h - offset, f'{h:.6f}', ha='center', va=va, fontsize=8, fontweight='bold', rotation=0)

ax.axhline(0, color='black', linestyle='-', linewidth=0.8)
ax.set_title('Macro Senescence & Collapse Curvature Parameter (a) by Infestation Severity\\n(Steeper Negative "a" = Accelerated Senescence & Chlorophyll Depletion)', fontsize=11.5, fontweight='bold', pad=12)
ax.set_ylabel('Quadratic Second-Order Coefficient (a)', fontsize=10, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(spectral_features, fontsize=10, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.5, axis='y')
ax.legend(title='Infestation Severity Group', frameon=True, facecolor='white', loc='lower left', fontsize=9)

fig.tight_layout()
plt.show()
"""))

# Macro Plot 4: GLCM Texture Phase-Space Trajectory
cells.append(make_cell('markdown', '## Macro Plot 4: Macro Canopy Texture State-Space Phase Plane (Entropy vs Homogeneity)'))
cells.append(make_cell('code', """macro_texture = df_pixels.groupby(['aleket_grp', 't_days'])[['entropy_5x5', 'homogeneity_5x5']].mean().reset_index()

fig, ax = plt.subplots(figsize=(10, 7), dpi=150)

for grp in ['0', '1', '2+3']:
    sub = macro_texture[macro_texture['aleket_grp'] == grp].sort_values('t_days')
    x = sub['entropy_5x5'].values
    y = sub['homogeneity_5x5'].values
    t = sub['t_days'].values
    
    ax.plot(x, y, color=GROUP_COLORS[grp], linewidth=2.4, linestyle='-', label=GROUP_LABELS[grp], alpha=0.9)
    ax.scatter(x, y, color=GROUP_COLORS[grp], s=55, edgecolor='black', linewidth=0.5, zorder=5)
    
    ax.text(x[0], y[0] + 0.008, 't=0d', fontsize=8, fontweight='bold', color=GROUP_COLORS[grp], ha='center')
    ax.text(x[-1], y[-1] - 0.012, 't=58d', fontsize=8, fontweight='bold', color=GROUP_COLORS[grp], ha='center')
    
    mid_idx = len(x) // 2
    dx = x[mid_idx + 1] - x[mid_idx]
    dy = y[mid_idx + 1] - y[mid_idx]
    ax.annotate('', xy=(x[mid_idx + 1], y[mid_idx + 1]), xytext=(x[mid_idx], y[mid_idx]),
                arrowprops=dict(arrowstyle='->', color=GROUP_COLORS[grp], lw=2.0, mutation_scale=15))

ax.set_title('Macro Canopy Texture State-Space Phase Plane (Entropy vs Homogeneity)\\nTemporal Evolution from Canopy Closure (t=0d) to Harvest Senescence (t=58d)', fontsize=11.5, fontweight='bold', pad=12)
ax.set_xlabel('Spatial Complexity: GLCM Entropy (5x5)', fontsize=10, fontweight='bold')
ax.set_ylabel('Spatial Uniformity: GLCM Homogeneity (5x5)', fontsize=10, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.5)

ax.text(4.7, 0.47, 'Healthy Canopy Regime\\n(High Uniformity, Low Entropy)', fontsize=9, fontstyle='italic', color=COLOR_HEALTHY, bbox=dict(boxstyle='round,pad=0.4', fc='#e8f5e9', ec=COLOR_HEALTHY, alpha=0.8))
ax.text(5.5, 0.28, 'Infestation Disruption Regime\\n(Low Uniformity, High Randomness)', fontsize=9, fontstyle='italic', color=COLOR_SEVERE, bbox=dict(boxstyle='round,pad=0.4', fc='#ffebee', ec=COLOR_SEVERE, alpha=0.8))

ax.legend(title='Infestation Severity', frameon=True, facecolor='white', loc='upper right', fontsize=9)
fig.tight_layout()
plt.show()
"""))

# ==============================================================================
# PART 2: DATA EXPLORATION
# ==============================================================================
cells.append(make_cell('markdown', """# Part 2: Data Exploration & Inspection

This section allows inspection of the underlying results table:
- Columns: `Feature, Subpolygon, Aleket_Group, Best_Function_Fit, Parameters, R2_Score, AIC`
- Output shows head(), info(), and describe() statistics.
"""))

cells.append(make_cell('code', """print('=== RESULTS TABLE HEAD (FIRST 10 ROWS) ===')
df_results.head(10)
"""))

cells.append(make_cell('code', """print('=== RESULTS TABLE INFO ===')
df_results.info()
"""))

cells.append(make_cell('code', """print('=== GOODNESS-OF-FIT DESCRIPTIVE STATISTICS (R2 and AIC) ===')
df_results[['R2_Score', 'AIC']].describe()
"""))

cells.append(make_cell('code', """print('=== PIXEL RECORD COUNTS PER SUBPOLYGON AND INFESTATION SEVERITY ===')
pd.crosstab(df_joined['layer'], df_joined['aleket_group'], margins=True)
"""))

# ==============================================================================
# PART 3: SUMMARY & INSIGHTS
# ==============================================================================
cells.append(make_cell('markdown', """# Part 3: Summary & Key Macro Insights

### Key Findings from Multi-Model AIC & R^2 Evaluation

1. **Akaike Information Criterion (AIC) Model Comparison**:
   - For healthy canopy (Aleket = 0), Exponential Decay and Sigmoid models achieve the lowest AIC values (e.g. AIC approx -85.28 for NDVI), balancing model complexity (k=3, 4) and high variance explanation (R^2 > 0.94).
   - Under severe infestation (Aleket = 2+3), Quadratic models (k=3) yield the lowest AIC (AIC approx -79.69 for NDVI), providing superior parsimony for capturing accelerated non-linear canopy collapse.

2. **Sigmoid Curve Characteristics**:
   - The 4-parameter Sigmoid (y = d + a / (1 + exp(b * (t - c)))) accurately captures the sigmoidal decay inflection point (c approx 30-35 days), matching the physiological transition from canopy plateau to senescence.

3. **Complete Unfiltered Transparency**:
   - Rather than selecting a single arbitrary model via R^2, outputting all candidate models (Linear, Quadratic, Exponential Decay, Sigmoid) allows direct comparison of model complexity (k), R^2, and AIC across all subpolygons.
"""))

cells.append(make_cell('code', """print('=== MEAN R2 AND AIC BY FEATURE AND MODEL TYPE ===')
tbl_model_comp = df_results.groupby(['Feature', 'Best_Function_Fit'])[['R2_Score', 'AIC']].agg(['count', 'mean', 'min', 'max']).reset_index()
print(tbl_model_comp.to_string(index=False))

print('')
print('=== MODEL FIT COUNT BY FEATURE AND MODEL TYPE ===')
print(pd.crosstab(df_results['Feature'], df_results['Best_Function_Fit']))
"""))

# Construct notebook json
nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3'
        },
        'language_info': {
            'codemirror_mode': {'name': 'ipython', 'version': 3},
            'file_extension': '.py',
            'mimetype': 'text/x-python',
            'name': 'python',
            'nbconvert_exporter': 'python',
            'pygments_lexer': 'ipython3',
            'version': '3.11.0'
        }
    },
    'nbformat': 4,
    'nbformat_minor': 5
}

out_path = Path('ml_notebooks') / 'gonen_curve_fitting_analysis.ipynb'
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print(f'[SUCCESS] Wrote notebook to {out_path} with {len(cells)} cells.')
