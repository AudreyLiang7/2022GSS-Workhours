# What Shapes the Workweek?
### Autonomy, Job Satisfaction, and the Limits of Prediction

Audrey Liang and Jeremy Wilmer · Wellesley College

How well do autonomy, job satisfaction, age, and education predict how many hours someone worked last week? This project uses the 2022 General Social Survey (GSS) to compare three prediction models and explore what they miss. It also examines whether the relationship between autonomy and work hours differs by job satisfaction, and whether adding full-time versus part-time status improves predictions.

**Repository:** [AudreyLiang7/2022GSS-Workhours](https://github.com/AudreyLiang7/2022GSS-Workhours)

## Where to start

Read the [poster](Liang.CapstonePoster.pdf) for the main findings, or open the [supplementary notebook](Supplementary_Analysis.ipynb) for the full analysis, figures, model results, explanations, and limitations. The notebook already contains its outputs, so you can read it without running the code.

The main findings are:

- The original four predictors explain relatively little variation in individual work hours. More complex models show no clear improvement over predicting the average workweek.
- Adding work status raises regression test R² from 0.051 to 0.395 on the same test workers. This is an exploratory extension using an already examined test set.
- Age has a curved relationship with work hours. Hours show little linear association with autonomy or job satisfaction, and the autonomy–hours interaction with satisfaction remains uncertain.

These observational findings do not establish causal effects.

## Run the notebook

Download the repository using **Code → Download ZIP**, then extract it. Keep the folders together. The included data allow the analysis to run without downloading the original survey again.

1. Open a terminal in the extracted project folder—the folder containing this README.
2. Install the Python dependencies:

   ```sh
   python3 -m pip install -r requirements.txt
   ```

3. Open `Supplementary_Analysis.ipynb` in Jupyter or VS Code. Select the Python environment with those dependencies installed, and run the cells from top to bottom. Use the project folder as the working directory.

The project was checked with Python 3.9 and the package versions in `requirements.txt`. The notebook uses the five scripts in `code/` and regenerates the analysis figures, tables, and summaries. Those generated outputs do not need to be present before you run it.

## Run the Shiny app

In R, install these packages once:

```r
install.packages(c("shiny", "sf"))
```

Set your working directory to the project folder, then run:

```r
shiny::runApp("shiny_app")
```

Select a region to explore work hours and prediction errors. In the lower panel, choose a predictor, adjust the other characteristics, compare models with and without work status, or change the dots’ color and transparency. Reported model metrics use all 349 test workers.

Keep the full project together when sharing the app. In addition to `app.R`, `explorer.R`, and the regional geometry, it reads `data/analysis_2022.csv` and three included result files:

```text
results/tables/regional_analysis.csv
results/tables/work_status_model_comparison.csv
results/diagnostics/tables/test_workers.csv
```

## Recreate the ShowMyData matrices

Both required views use [ShowMyData’s Correlation: Multiple Measures app](https://showmydata.shinyapps.io/multiplecorrelations/). Load [showmydata_input.csv](data/showmydata_input.csv), which contains all 1,744 complete-case workers. Keep the column order: hours last week, autonomy, job satisfaction, age, education.

| View | Dashboard | Saved figure | Transformation |
| --- | --- | --- | --- |
| Original scales / Pearson | [Open ShowMyData](https://showmydata.shinyapps.io/multiplecorrelations/) | [View matrix](figures/showmydata/pearson.png) | Percentile ranks off |
| Percentile ranks / Spearman | [Open ShowMyData](https://showmydata.shinyapps.io/multiplecorrelations/) | [View matrix](figures/showmydata/spearman.png) | OPTIONS → Transform data → percentile rank on |

The dashboard links open the public app; they do not restore a saved data session. For both exports, use point size 11, jitter 50, and opacity 18. Show data in the upper/right panels and statistics in the lower/left panels, including n and 95% confidence intervals. Color by correlation strength using purple, show two statistic digits, and fit both straight lines and splines with smoothness 50.

The [additional three-variable matrix](figures/showmydata/hours_autonomy_satisfaction.png) uses the first three columns of the same file. Python reproduces the input data, correlations, and substantive poster plots; final cosmetic edits may differ.

## Data and files

| Folder | Contents |
| --- | --- |
| `code/` | Python scripts supporting the notebook |
| `data/` | Necessary GSS source columns, the analytic sample, and ShowMyData input |
| `figures/showmydata/` | Official ShowMyData exports used in the poster and notebook |
| `results/` | Three CSV files that let Shiny start without rerunning Python |
| `shiny_app/` | R app code and regional geometry |

The source is the [NORC GSS 2022 Stata release](https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2022_stata.zip). The included source extract retains only the 13 columns needed for this project, while preserving all 4,149 records so the exclusions and survey-based regional intervals can be reproduced. Cleaning yields 1,744 complete-case workers and excludes 202 eligible workers missing a core measure. The models use an 80/20 training/test split with seed 340. Variable definitions and analytical decisions appear in the notebook.

To download the original release and rebuild the source extract, run:

```sh
python3 code/prepare_data.py --download
```

The map uses [U.S. Census 2022 cartographic boundaries](https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_state_20m.zip), grouped into broad interview regions in the lower 48. The estimates describe regions rather than individual states.


