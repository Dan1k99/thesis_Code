# Comprehensive Research & Presentation Guide: Remote Sensing, Machine Learning, and Deep Learning for *Orobanche* (Broomrape/Aleket) Infestation Detection

---

## 1. Executive Summary & Core Scientific Framework

### 1.1 The Agricultural Threat: *Orobanche* spp. (Broomrape / Aleket)
* ***Orobanche* (Broomrape/Aleket)** is an obligate root-parasitic flowering plant affecting major cash crops (e.g., processing tomatoes, sunflowers, carrots, legumes).
* **Physiological Parasitism:** *Orobanche* lacks functional chlorophyll and photosynthetic machinery. It attaches directly to host plant root vascular systems via haustoria, aggressively extracting water, minerals, and carbohydrates.
* **The "Invisible" Subterranean Phase:** The physiological degradation and yield loss occur underground long before parasitic floral spikes emerge above the soil surface. By the time visual flowers are detected by farmers in the field, severe structural damage has already occurred, rendering traditional herbicide applications ineffective or damaging to the host crop.

### 1.2 Remote Sensing Rationale: Detecting the Host Stress Signature
Since *Orobanche* cannot be directly imaged prior to emergence, our approach leverages high-resolution multi-spectral satellite imagery to capture the **indirect physiological stress signature** inflicted on the host canopy across four dimensions:

1. **Spectral Physiology (Vegetation Indices):**
   * **NDVI (Normalized Difference Vegetation Index):** $\frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ — Measures global canopy density and overall photosynthetic vigor. As the root vascular system collapses under parasitic drain, NDVI declines monotonically.
   * **GNDVI (Green NDVI):** $\frac{\text{NIR} - \text{Green}}{\text{NIR} + \text{Green}}$ — Highly sensitive to subtle variations in leaf chlorophyll concentration. Acts as an early-stage proxy for chlorosis (yellowing) before red-band saturation occurs.
   * **NDRE (Normalized Difference Red Edge):** $\frac{\text{NIR} - \text{RedEdge}}{\text{NIR} + \text{RedEdge}}$ — Red-edge spectral bands penetrate deeper into dense crop canopies, detecting early chlorophyll degradation and cellular breakdown before visible canopy collapse.
   * **Green/Red Ratio:** $\frac{\text{Green}}{\text{Red}}$ — Tracks pigment degradation by contrasting green leaf reflectance against red chlorophyll absorption.

2. **Spatial Texture & Geometry (Gray-Level Co-occurrence Matrix - GLCM):**
   * Parasitic root drain is non-uniform; it creates localized patchiness, uneven growth, and leaf rolling.
   * Using a $5\times 5$ sliding window on 8-bit quantized spectral imagery across 4 directions ($0^\circ, 45^\circ, 90^\circ, 135^\circ$), we extract textural metrics:
     * **Homogeneity:** Measures spatial uniformity. Healthy crops exhibit high structural uniformity; infestation disruptions cause Homogeneity to drop.
     * **Entropy:** Measures structural chaos/randomness. Localized vegetative collapse increases spatial randomness.
     * **ASM (Angular Second Moment):** Measures textural order/uniformity. Infected fields exhibit high local variance, leading to an ASM decrease.

3. **Temporal Dynamics (The 56-Day Observation Window):**
   * A single satellite snapshot cannot distinguish parasitic stress from soil spatial variability, moisture anomalies, or management practices.
   * We pull PlanetScope satellite imagery over a **56-day window** prior to ground-truth field sampling. Temporal trajectories (spaghetti plots overlaid with LOESS non-parametric regression) track the rate of physiological decay (slopes and deltas).

4. **Spatial Dynamics & Boundary Buffer Analysis:**
   * Infestations often originate along field edges (spread by farming equipment, irrigation, animals, or wind).
   * Projecting coordinates to local metric CRS (Israel UTM Zone 36N, `EPSG:32636`) allows computing metric inward distance buffers ($0.5\text{ m}$ to $5.0\text{ m}$) and distance-to-border standard deviation curves to separate core canopy dynamics from edge effects.

---

## 2. Research Objectives & Problem Formulation

### 2.1 Primary Research Question
*Can spatio-temporal remote sensing features—extracted from high-resolution multi-spectral satellite time-series—be leveraged to detect, characterize, and predict historical and active *Orobanche* infestation in agricultural fields?*

### 2.2 Applied Agronomic Goals (Precision Agriculture)
1. **Historical Site Risk Mapping:** Identify specific zones within fields that suffered past infestation, providing actionable intelligence to growers.
2. **Targeted / Variable-Rate Spraying (Precision Ag):** Shift from uniform, broad-acre herbicide application to micro-targeted spraying (*Precision Agriculture*), reducing chemical usage, environmental toxicity, and input costs.
3. **Multi-Feature Evaluation:** Quantify whether individual spectral, textural, or temporal features are sufficient for prediction, or if multi-variate Machine Learning / Deep Learning models are strictly required.

---

## 3. Data Pipeline & Methodology (Technical Architecture)

```
 Raw Vector Layers (GPKG) & Ground-Truth CSVs
               │
               ▼
 Attribute Standardization & Severity Mapping (Aleket_cnt: 0, 1, 2, 3)
               │
               ▼
 Planet API Quick-Search (<10% Cloud Cover, 56-Day Window, PSScene 4/8-band)
               │
               ▼
 High-Resolution Orthotile Download & UDM2 Quality Masking (>80% Clear)
               │
 ┌─────────────┴────────────────────────────────────────┐
 ▼                                                      ▼
Sample-Level Trajectories                        Pixel-Level Dense Datasets
(Point Extraction & Slopes)                      (Full Grid, Relative Spatial NDVI)
 └─────────────┬────────────────────────────────────────┘
               ▼
 Feature Extraction: Spectral Indices (NDVI, GNDVI, NDRE, G/R) + GLCM (Homogeneity, Entropy, ASM)
               │
               ▼
 Statistical Analysis: Spearman Correlations, Mann-Whitney U Tests, LOESS Trajectories
```

### 3.1 Data Sources & Satellite Setup
* **Ground-Truth Datasets:** Multi-year field sampling datasets spanning historical baselines (**2010–2012**) and modern monitors (**2025**, e.g., *Gonen_2025*, *Monitor_GDD714*, *Monitor_GDD562*, *Havat_mataim*, *Sasa_7*, *hazorea*).
* **Satellite Infrastructure:** Planet Labs API (Orders API v2 & Quick-Search API).
  * **Asset Type:** `PSScene` (Surface Reflectance `analytic_sr_udm2`, 3m spatial resolution).
  * **Filtering:** Cloud cover $<10\%$, clear pixel ratio $>80\%$ via UDM2 masks.
  * **Temporal Framing:** 56-day observation window preceding ground-truth field sampling dates, discretized into 8 distinct 7-day temporal bins (Early: 56–37d, Mid: 36–18d, Late: 17–0d).

### 3.2 Geospatial & Data Standardization Hygiene
* **CRS Alignment Assertion:** All spatial calculations (buffers, distances, point-in-polygon spatial joins) are executed strictly after projecting unprojected coordinates (`EPSG:4326` WGS84) to local metric projected systems (**UTM Zone 36N `EPSG:32636`** or **Israel TM `EPSG:2039`**).
* **Severity Category Mapping:** Standardized target attribute `Aleket_cnt` into 4 discrete ordinal severity classes:
  * **0:** Healthy / Non-infested ($n_{\text{healthy}}$)
  * **1:** Low Infestation
  * **2:** Medium Infestation
  * **3:** Severe Infestation
  *(For 2025 monitor data, continuous 1-100 severity scores were scaled into standard 0–3 categorical indices).*

### 3.3 Feature Engineering Strategy
1. **Spectral Indices:** $NDVI$, $GNDVI$, $NDRE$, $\text{Green/Red Ratio}$.
2. **Textural Features (GLCM $5\times 5$):** $Homogeneity$, $Entropy$, $ASM$.
3. **Temporal Dynamic Features:**
   * **Trajectory Slopes:** Linear regression slope ($\beta_1$) fitted over the 56-day window per point/pixel.
   * **Delta Collapse:** $\Delta_{\text{NDVI}} = \text{NDVI}_{\text{Late}} - \text{NDVI}_{\text{Early}}$.
4. **Spatial Normalization:**
   * **Relative Spatial NDVI:** $\text{NDVI}_{\text{rel}}(i, t) = \text{NDVI}(i, t) - \bar{\text{NDVI}}_{\text{field}}(t)$, isolating intra-field spatial anomalies from field-wide seasonal or irrigation trends.

---

## 4. Key Results & Empirical Findings

### 4.1 Statistical Evaluation & Hypothesis Testing
* **Spearman Rank Correlation Matrices ($r_s$):** Evaluated monotonic relationships between terminal infestation severity (`Aleket_cnt`) and temporal feature slopes/deltas.
* **Mann-Whitney U Significance Testing:** Non-parametric two-tailed testing to validate whether degradation trajectories of healthy ($0$) vs. infested ($>0$) groups differ significantly.
* **Global LOESS Spaghetti Curves:** Aggregated trajectories overlaid with LOESS-smoothed trend lines across all monitored fields.

### 4.2 The Critical Finding: Limitations of Single-Feature Prediction
> **CORE RESULT:** *No single spectral index (NDVI, GNDVI, NDRE, G/R Ratio), textural metric (Homogeneity, Entropy, ASM), or temporal slope exhibited a sufficiently strong individual correlation ($r_s$) to serve as a standalone predictor for Orobanche infestation.*

#### Why Single Features Fail:
1. **Intra-Field Soil & Management Noise:** Soil salinity, compaction, irrigation gradients, and micro-relief induce local spectral variance that overlaps with mild parasitic stress.
2. **Dynamic Canopy Saturation:** Broad NDVI saturates at high leaf area index (LAI), masking subtle initial subterranean parasitic drain.
3. **Non-Linear Feature Interaction:** Parasitic impact is inherently multi-dimensional—requiring simultaneous observation of chlorophyll decline, structural order breakdown, and temporal acceleration of decay.

---

## 5. Conclusions & Advanced Machine Learning / Deep Learning Roadmap

### 5.1 Main Conclusions to Date
1. Univariate statistical modeling and traditional index thresholding are insufficient for robust *Orobanche* early detection.
2. Multi-spectral spectral decay combined with textural spatial heterogeneity provides a rich multi-dimensional signal, but requires non-linear machine learning models to untangle soil/crop noise.

---

### 5.2 Next Steps: Machine Learning & Deep Learning Strategy

```
                           ┌─────────────────────────────────────────┐
                           │      Next-Phase Modeling Strategy       │
                           └────────────────────┬────────────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
   1. Tabular Machine Learning                                  2. Pixel-Level Deep Learning
    (Sample-Level Data Points)                                  (Dense Spatio-Temporal Grids)
                 │                                                             │
      ┌──────────┴──────────┐                                       ┌──────────┴──────────┐
      ▼                     ▼                                       ▼                     ▼
   XGBoost            Random Forest                       Foundation Model           Hybrid Model
(Gradient Tree)     (Feature Importance)                      Fine-Tuning            (LSTM + Transformer)
                                                          (Clay / SatMAE / Prithvi)  (Time-Series + Spatial)
```

#### 1. Tabular Machine Learning (Sample-Level Data)
* **Target:** Train gradient-boosted decision trees (**XGBoost**, LightGBM, Random Forest) on the extracted sample-level tabular datasets.
* **Input Features:** Vectorized compilation of 56-day spectral trajectories, GLCM texture metrics, temporal slopes ($\beta_1$), phase deltas ($\Delta$), relative spatial anomalies ($\text{NDVI}_{\text{rel}}$), and metric edge proximity distances.
* **Objective:** Capture complex non-linear feature interactions and rank feature importance for field-level classification.

#### 2. Pixel-Level Deep Learning (Dense Temporal Grids)
* **Approach A: Satellite Foundation Model Fine-Tuning**
  * Utilize self-supervised Foundation Models pre-trained on massive multi-spectral satellite corpora (e.g., **Clay**, **SatMAE**, **Prithvi**).
  * Fine-tune the pre-trained encoder weights on our pixel-level dense time-series grids to transfer rich geospatial representation priors to the *Orobanche* classification task.
* **Approach B: Hybrid LSTM + Transformer Architecture**
  * **LSTM / GRU Component (Temporal Encoder):** Process the 56-day sequential multi-spectral observations per pixel, learning long-term dependencies and physiological decay curves over time.
  * **Transformer / Spatial Attention Component (Spatial Encoder):** Apply multi-head self-attention across spatial pixel neighborhoods, modeling how a pixel's temporal decay compares to surrounding crop pixels in the same field.
  * **Output Layer:** Dense spatial prediction map classifying each pixel into infestation risk categories to generate precision spraying prescription maps for growers.

---

## 6. Presentation Q&A & Technical Cheat Sheet

| Technical Topic | Cheat Sheet Answer / Key Facts |
| :--- | :--- |
| **Why 56 Days?** | 56 days represents the typical agronomic window prior to ground sampling where parasitic subterranean attachment accelerates and canopy stress becomes detectable. |
| **Why High-Res (Planet)?** | Public satellites like Sentinel-2 (10m) or Landsat (30m) average out pixel values. PlanetScope (3m spatial resolution) isolates individual crop rows and localized parasitic patches. |
| **Why GLCM Texture?** | *Orobanche* causes patchy, non-uniform crop collapse. Texture metrics (Homogeneity $\downarrow$, Entropy $\uparrow$) capture spatial chaos even when mean NDVI drops are subtle. |
| **Why Metric CRS (UTM 36N)?** | Distance buffer calculations on unprojected Lat/Lon (`EPSG:4326`) yield angular degrees, causing major spatial scale errors. UTM 36N (`EPSG:32636`) measures distances in exact meters. |
| **Why Move to ML/DL?** | Single vegetation indices suffer from intra-field soil noise and canopy saturation. ML (XGBoost) and DL (LSTM + Transformer) can model complex, multi-variable spatio-temporal interactions. |
