
## Replication code

This directory contains the code used to prepare the analytical data and reproduce the figures and tables for the manuscript and Supplementary Information. The workflow combines Python and R. Scripts should be run from the project directory described below; the directory containing this README is treated as `Code/` in the project structure.

## 1. Project structure

```text
project-root/
├── Code/
│   ├── stata/
│   ├── python/
│   └── R/
├── Data/
│   ├── raw/       # source data
│   ├── temp/      # intermediate files and model objects
│   └── use/       # analysis-ready data
└── Results/
    ├── Figures/
    └── Tables/
```
The code uses this structure when resolving input and output paths. Python notebooks should be opened from `Code/python/` and the R Markdown file from `Code/R/`. 

Only the top-level scripts listed in this README are required for reproduction. Development-stage and archived files are not part of the final replication workflow.

## 2. Software

The workflow requires:

- **R**, with `caret`, `FactoMineR`,`factoextra`, `haven`, `dplyr`, `tidyr`, `purrr`, `stringr`, `tibble`, `ggplot2`, `ggtext`, `grid`, `gtable`, `patchwork`, `scales`, `MatchIt` and `cobalt`; 
- **Python 3**, with `pandas`, `numpy`, `matplotlib`, `scipy`, `geopandas`, `shapely`, `pyogrio`, `rasterio`, `statsmodels`, `openpyxl` and `tqdm`.


## 3. Replication Guide 
Please follow the steps in the order listed below. 
 
**Step 1. Data Preparation **
1. Run data_processing.Rmd (R) Purpose: Handle null values and remove insignificant or collinear variables for model comparison, model1 and model2.

**Step 2. Data Analysis and Visualization **

1. Run 1.fdi_distribution.py (Python) Purpose: Describe global distribution of energy transition minerals and generate Figure 1a and 1b. 

2. Run figure1.Rmd (R) Purpose: Calculate HHI before FDI and HHI after FDI and calculate contributions of MSP and Non_MSP. And then generate Figure 1c and 1d.

3. Run figure2.Rmd (R) Purpose: First, calculate proportion of FDI type to generate Figure 2a and 2b. Then, describe the top three home countries by Sankey plots (Figure S1a & S1b). Finally, describe distribution of mineral and investment volume across the top 10 mining firms for MSP investors (Figure 2c) and non-MSP investors (Figure 2d)

4. Run kmeans.Rmd (R) Purpose: Do the clustering analysis to generate Figure 3a.

5. Run 2.model_comparison.py (Python) Purpose: Compare performance of 6 machine learning models for model 1 and model2. Generate Figure 3b and 4c. 

6. Run 3.SHAP-model1.py (Python) Purpose: Do the analysis for model1: differences in the driving mechanism of outward FDI to generate Figure 3c and 3d. 

7. Run figure4.Rmd (R) Purpose: Identify distribution of FDI-financed mining development stages by MSP versus non MSP investors to generate Figure 4a, 4b and S3.

8. Run 4.SHAP-model2.py (Python) Purpose: Do the analysis for model2: motivations behind stage choice in mining FDI. Then, generate Figure 4d and 4e. 

9. Run Robustness.Rmd (R) Purpose: Data preparation for robustness check.

10. Run 5.Robust-check.py (Python) Purpose:  Do the robustness check and generate Figure S2.
