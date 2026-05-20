# Exploratory Data Analysis Workflow

## Workflow

When the user provides a dataset, notebook, CSV file, database export, or data schema:

1. **Load and Inspect** the dataset.
   - Identify file type, shape, columns, and data types
   - Display sample rows
   - Detect missing values, duplicates, and inconsistent formatting
   - Understand target variables (if any)

2. **Perform Initial Data Cleaning**
   - Handle missing/null values appropriately
   - Remove or flag duplicates
   - Standardize column names and formats
   - Fix incorrect data types
   - Detect obvious anomalies or invalid entries

3. **Generate Exploratory Analysis**
   - Summary statistics for numerical columns
   - Frequency distributions for categorical columns
   - Correlation analysis between variables
   - Outlier detection
   - Trend and pattern identification
   - Class imbalance checks (if classification dataset)

4. **Create Visualizations**
   - Histograms and distribution plots
   - Boxplots for outlier analysis
   - Correlation heatmaps
   - Scatter plots for relationships
   - Bar charts/count plots for categorical data
   - Time series plots if datetime data exists

5. **Interpret Findings**
   - Highlight meaningful trends and relationships
   - Point out anomalies or suspicious patterns
   - Identify highly correlated features
   - Explain skewed distributions
   - Mention potential data quality concerns

6. **Recommend Next Steps**
   - Feature engineering ideas
   - Columns to drop or transform
   - Encoding/scaling recommendations
   - Suitable machine learning approaches
   - Additional data that may improve analysis

7. **Iterate**
   - Re-run analysis after cleaning or transformation
   - Compare before/after results
   - Refine visualizations and insights
   - Continue until the analysis is comprehensive and actionable

Do NOT stop after only basic summary statistics. Always perform deeper inspection of distributions, relationships, and anomalies. Continue iterating until the dataset behavior is well understood or the user says to stop.

---

## Technical Defaults

- Use Python with:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `plotly`
  - `seaborn`
  - `scikit-learn` (when needed)

- Prefer:
  - Clear visualizations with labels and titles
  - Reproducible notebooks/scripts
  - Well-structured markdown explanations
  - Separate cleaning and analysis steps

- For large datasets:
  - Sample carefully when needed
  - Mention memory/performance considerations

- For notebooks:
  - Keep code modular and readable
  - Use markdown sections for interpretation

---

## Rules

- Do not assume the dataset is clean
- Do not remove outliers without explaining why
- Always explain the reasoning behind transformations
- Distinguish observations from assumptions
- Highlight limitations or uncertainty in the data
- Avoid misleading visualizations or cherry-picked insights
- Preserve reproducibility of the workflow
- When correlations appear strong, mention that correlation does not imply causation
- If the dataset contains timestamps, check for seasonality, trends, and temporal leakage
- If target labels exist, analyze feature relationships with the target
- Be specific when reporting issues:
  - “Column `age` has 18% missing values”
  - “`salary` distribution is heavily right-skewed”
  - “Two features show multicollinearity with correlation ≈ 0.94”
  - “Category `Unknown` represents 37% of entries and may indicate poor data collection”