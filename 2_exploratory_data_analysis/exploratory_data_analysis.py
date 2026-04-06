import marimo

__generated_with = "0.22.4"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Imports
    """)
    return


@app.cell
def _():
    import marimo as mo

    from typing import Dict, Tuple, List
    from itertools import combinations_with_replacement

    import pandas as pd
    import numpy as np
    from scipy.stats import chi2, chi2_contingency

    import matplotlib.pyplot as plt
    import seaborn as sns
    import plotly.graph_objects as go
    import plotly.express as px

    return (
        chi2,
        chi2_contingency,
        combinations_with_replacement,
        mo,
        np,
        pd,
        px,
    )


@app.cell
def _(pd):
    train_df = pd.read_csv("../data/Train.csv")
    test_df = pd.read_csv('../data/Test.csv')
    var_defs_df = pd.read_csv("../data/VariableDefinitions.csv")
    return test_df, train_df, var_defs_df


@app.cell
def _(var_defs_df):
    var_defs_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    NOTES:
    * Monetary values are in in-country currencies and could be monthly or annual, meaning that they are not comprable accross countries.
    * Some of the values are based on 'perception' which is biased across samples.
    """)
    return


@app.cell
def _(train_df):
    train_df.rename(
        columns={
            "perception_insurance_companies_dont_insure_businesses_like_yours": "pic_di_businesses_like_yours"
        },
        inplace=True
    )

    train_df
    return


@app.cell
def _(test_df):
    test_df.rename(
        columns={
            "perception_insurance_companies_dont_insure_businesses_like_yours": "pic_di_businesses_like_yours"
        },
        inplace=True
    )
    test_df
    return


@app.cell
def _(train_df):
    categorical_features = [
        "country",
        "attitude_stable_business_environment",
        "attitude_worried_shutdown",
        "compliance_income_tax",
        "perception_insurance_doesnt_cover_losses",
        "perception_cannot_afford_insurance",
        "motor_vehicle_insurance",
        "has_mobile_money",
        "current_problem_cash_flow",
        "has_cellphone",
        "owner_sex",
        "offers_credit_to_customers",
        "attitude_satisfied_with_achievement",
        "has_credit_card",
        "keeps_financial_records",
        "pic_di_businesses_like_yours",
        "perception_insurance_important",
        "has_insurance",
        "covid_essential_service",
        "attitude_more_successful_next_year",
        "problem_sourcing_money",
        "marketing_word_of_mouth",
        "has_loan_account",
        "has_internet_banking",
        "has_debit_card",
        "future_risk_theft_stock",
        "medical_insurance",
        "funeral_insurance",
        "motivation_make_more_money",
        "uses_friends_family_savings",
        "uses_informal_lender",
    ]

    numerical_features = [
        "owner_age",
        "personal_income",
        "business_expenses",
        "business_turnover",
        "business_age_years",
        "business_age_months",
    ]

    all_features = categorical_features + numerical_features

    target_df = train_df[["ID", "Target"]]
    return all_features, categorical_features


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data Cleaning
    """)
    return


@app.cell
def _(pd):
    def standardise_text_in_categoricals(df: pd.DataFrame) -> pd.DataFrame:

        categorical_features = df.select_dtypes(include=['object', 'category', 'str']).columns.tolist()

        for col in categorical_features:
            series = df[col].astype("string").str.strip() \
            .str.lower() \
            .replace(r"[^a-z0-9\s]+", "", regex=True) \
            .replace(r"\s+", " ", regex=True).str.strip() \
            .str.replace(" ", "_", regex=False) \
            .str.replace("0", "no")

            df[col] = series.astype("object")

        return df

    return (standardise_text_in_categoricals,)


@app.cell
def _(categorical_features, standardise_text_in_categoricals, train_df):
    cleaned_train_df = train_df.copy()

    cleaned_train_df[categorical_features] = standardise_text_in_categoricals(cleaned_train_df[categorical_features])
    return (cleaned_train_df,)


@app.cell
def _(categorical_features, standardise_text_in_categoricals, test_df):
    cleaned_test_df = test_df.copy()

    cleaned_test_df[categorical_features] = standardise_text_in_categoricals(cleaned_test_df[categorical_features])
    return (cleaned_test_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Missing Data Exploration
    """)
    return


@app.cell
def _(cleaned_train_df, px):
    null_counts = cleaned_train_df.isna().sum().sort_values(ascending=False).reset_index()

    null_counts.columns = ["column", "null_count"]

    _fig = px.bar(
        null_counts,
        x="null_count",
        y="column",
        title="Null Counts per Column"
    )

    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can see that many columns are affected by missing data, in some cases almost half of the column's data is missing!
    The columns that are affected the most seem to be the categorical type columns, with the exception of `business_age_months` which is numeric and missing ~4000 records.

    Importantly, with so much missing data we should check the type of missingness we are dealing with:
    - **MCAR** (Missing Completely at Random): These are purely random missing data points, for example a few surveyors may not have captured the record, there is not pattern to the missingness.
    - **MAR** (Missing at Random): These are missing values which may have some correlation, for example if we found that the missing `has_cellphone` records correspond with the missing `uses_mobile_money` records.
    - **MNAR** (Missing not at Random): This is where missingness clearly follows a pattern, for example if missing records are attributed to interviewees in a particular country.
    """)
    return


@app.cell
def _(cleaned_train_df, px):
    missingness_per_country = cleaned_train_df.groupby("country").apply(lambda x: x.isnull().mean()).round(3)

    _fig = px.imshow(
        missingness_per_country,
        title="Missingness Proportion by Country and Column",
        text_auto=True
    )

    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It is clear that each country has columns which are completely left out, making the majority of the missing data MNAR. This is challenging because imputation accross countries can lead to very misleading and biased values.

    Strategies to try:
    1. Pure imputation (KNN or MICE) - I doubt this will yield good results but we can try.
    2. Imputation on values with less than 10% missing data (assume MAR/MCAR), and an unknown fill on the others.
    3. Stick to imputing within a particular country.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Known Data Exploration
    """)
    return


@app.cell
def _(all_features, mo):
    ui_feature_dropdown = mo.ui.dropdown(all_features, value="has_cellphone", allow_select_none=False)
    ui_bar_mode = mo.ui.dropdown(["group", "stack", "overlay"], value="group", allow_select_none=False)
    return ui_bar_mode, ui_feature_dropdown


@app.cell
def _(cleaned_train_df, mo, px, ui_bar_mode, ui_feature_dropdown):
    _fig = px.histogram(
        cleaned_train_df,
        x=ui_feature_dropdown.value,
        color="Target",
        barmode=ui_bar_mode.value,
        title=f"Histogram of {ui_feature_dropdown.value}"
    )

    mo.vstack([
        ui_feature_dropdown,
        ui_bar_mode,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Chi-Squared Independence Test for Categoricals
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A $\chi^2$ independence test tells us whether two categoricals depend on each other.

    To begin we start with a contingency table which tallies up the counts per grouping.
    """)
    return


@app.cell
def _(cleaned_train_df, pd):
    has_cellphone_crosstab = pd.crosstab(
        cleaned_train_df["Target"],
        columns=cleaned_train_df["has_cellphone"],
        margins=True,
        margins_name="Total"
    )

    has_cellphone_crosstab
    return (has_cellphone_crosstab,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Given these counts we would expect the following if the two features, i.e. `Target` and `has_cellphone`, to have the following behaviour assuming they are independent: **The proportion of `High's`, `Medium's` and `Low's` should be the same regardless of the split between `yes` and `no` for having a cellphone.**

    For example we can see that `High` accounts for 464/7674 (~6%) of the total data, so if the two features are independent then `High` should account for ~6% of the total `no` values and ~6% of the total `yes` values:

    So the expected values of the first row of the contingency tables are:
    * 464/7674 * 1471 $\approx$ 89 `no` values
    * 464/7674 * 6203 $\approx$ 375 `yes` values

    But we actually got 46 and 418 `High` values respectively. We could repeat this for `Mediums` and `Lows`.

    The $\chi^2$ statistic is a measure of how far we are from the expected values:

    $$
    \chi^2 = \sum_{i=1}^{n}{\frac{\left({\text{observed}}-{\text{expected}}\right)^{2}}{\text{expected}}}
    $$
    """)
    return


@app.cell
def _(has_cellphone_crosstab, np, pd):
    row_totals = has_cellphone_crosstab.loc[["High", "Low", "Medium"], "Total"]
    col_totals = has_cellphone_crosstab.loc["Total", ["no", "yes"]]
    grand_total = has_cellphone_crosstab.loc["Total", "Total"]

    expected = pd.DataFrame(
        np.outer(row_totals, col_totals) / grand_total,
        index=row_totals.index,
        columns=col_totals.index
    )

    expected
    return (expected,)


@app.cell
def _(has_cellphone_crosstab):
    observed = has_cellphone_crosstab.loc[["High", "Low", "Medium"], ["no", "yes"]]

    observed
    return (observed,)


@app.cell
def _(expected, observed):
    chi2_stat = (((observed - expected ) ** 2)/ expected).sum().sum()

    chi2_stat
    return (chi2_stat,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Chi-Squared distribution is a distribution which models $k$ independent standard normal random variables. I.e. given an $X$ which can be modelled as a sum of square normal variables, the the $X$ values follow a Chi-squared distribution:

    $$
    X = \sum_{i=1}^{k}{Z_i^2}
    $$

    Where each $Z$ is a standard normal variable then $X\sim \chi^{2}$.

    Now the sum of observed minus expected squared divided by expected will follow a square normal distribution by the Central Limit Theorem.

    $k$ is the number of 'free parameters' i.e. values which can vary, this is equivalent to: (observed rows-1) * (observed columns - 1) of our contingency data table.
    """)
    return


@app.cell
def _(chi2, chi2_stat, np, observed, px):
    _dof = (observed.shape[0] - 1) * (observed.shape[1] - 1)

    _x = np.linspace(0, 200, 500)
    _y = chi2.pdf(_x, df=_dof)
    _p_value = chi2.sf(chi2_stat, df=_dof)

    _fig = px.line(x=_x, y=_y, labels={"x": "Chi-squared statistic", "y": "Probability Density"}, title=f"Chi-squared Distribution (df={_dof})")
    _fig.add_vline(x=chi2_stat, line_dash="dash", line_color="red",
                  annotation_text=f"χ²={chi2_stat:.2f}, p={_p_value:.4f}",
                  annotation_position="top right")

    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - The null hypothesis is that the two features are indpendent.
    - The alternative hypothesis is that the two features are not independent.

    It is clear with a p-value of 0.0000... that the null hypothesis is highly unlikely, thus we accept the alternative hypothesis and state that `Target` and `has_cellphone` are not independent.
    """)
    return


@app.cell
def _(categorical_features, chi2_contingency, cleaned_train_df, pd):
    chi2_independence_results = []

    for col in categorical_features:
        _observed = pd.crosstab(cleaned_train_df["Target"], cleaned_train_df[col])
        _chi2_stat, _p_value, _dof, _expected = chi2_contingency(_observed)
        chi2_independence_results.append({"feature": col, "chi2": _chi2_stat, "p_value": _p_value, "dof": _dof})

    chi2_results_df = pd.DataFrame(chi2_independence_results)

    chi2_results_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cramer's $V$ Statistic
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cramer's V is a correlation statistic for categorical data:

    $$
    V = \sqrt{\frac{\chi^{2}}{n\cdot \text{min}(r-1, c-1)}}
    $$

    Where:
    * $\chi^{2}$ is the Chi-Squared statistic
    * $n$ is the number of observations
    * $r$ is the number of rows in your contingency table
    * $c$ is the columns in your contingency table

    Cramer's $V$ will always be between 0 and 1, where a value closer to 1 indicates a strong association and a value closer to 0 indicates a weaker association.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Where does that denominator come from? Well imagine we had data that had perfect association like this:

    |          | Col 1 | Col 2 | Col 3 |
    |----------|-------|-------|-------|
    | **Row 1** | n/3  | 0     | 0     |
    | **Row 2** | 0    | n/3   | 0     |
    | **Row 3** | 0    | 0     | n/3   |

    This would have a $\chi^{2}$ statistic of $2n$, which is equal to $n\cdot \text{min}(2, 2)$ i.e $n\cdot 2$ and so would have a $V$ statistic of 1.

    The value of $n\cdot \text{min}(r-1, c-1)$ is an upper bound for the 'perfect dependency' $\chi^{2}$ statistic, like a $\chi^{2}_{\text{max}}$.
    """)
    return


@app.cell
def _(chi2_contingency, np, pd):
    def cramers_v(feature_1: pd.Series, feature_2: pd.Series) -> float:

        contingency_table = pd.crosstab(feature_1, feature_2)
        chi2 = chi2_contingency(contingency_table)[0]
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape) - 1
        if min_dim == 0:
            return 0
        return np.sqrt(chi2 / (n * min_dim))

    return (cramers_v,)


@app.cell
def _(
    categorical_features,
    cleaned_train_df,
    combinations_with_replacement,
    cramers_v,
    pd,
):
    categorical_corr_df = pd.DataFrame(index=categorical_features, columns=categorical_features)

    for feature_1, feature_2 in combinations_with_replacement(categorical_features, 2):
    
        v_corr = cramers_v(cleaned_train_df[feature_1], cleaned_train_df[feature_2])

        categorical_corr_df.loc[feature_1, feature_2] = v_corr

        if feature_1 != feature_2:
            categorical_corr_df.loc[feature_2, feature_1] = v_corr

    categorical_corr_df
    return (categorical_corr_df,)


@app.cell
def _(categorical_features, mo):
    ui_categoricals_multiselect = mo.ui.multiselect(categorical_features, categorical_features)
    return (ui_categoricals_multiselect,)


@app.cell
def _(categorical_corr_df, mo, px, ui_categoricals_multiselect):
    _fig = px.imshow(
        categorical_corr_df.loc[ui_categoricals_multiselect.value, ui_categoricals_multiselect.value],
        text_auto=True,
        title="Categorical Correlation Cramer's V",
        aspect="auto"
    )

    mo.vstack([
        ui_categoricals_multiselect,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell
def _(categorical_features, mo):
    ui_categorical_feature_chart_dropdown = mo.ui.dropdown(categorical_features, value="has_cellphone", allow_select_none=False)
    ui_categorical_feature_split_dropdown = mo.ui.dropdown(categorical_features, value="funeral_insurance", allow_select_none=False)
    return (
        ui_categorical_feature_chart_dropdown,
        ui_categorical_feature_split_dropdown,
    )


@app.cell
def _(
    cleaned_train_df,
    mo,
    px,
    ui_categorical_feature_chart_dropdown,
    ui_categorical_feature_split_dropdown,
):
    _fig = px.histogram(
        cleaned_train_df,
        x=ui_categorical_feature_chart_dropdown.value,
        color=ui_categorical_feature_split_dropdown.value,
        barmode="group",
        title=f"Histogram of {ui_categorical_feature_chart_dropdown.value} Split by {ui_categorical_feature_split_dropdown.value}",
    )

    mo.vstack([
        ui_categorical_feature_chart_dropdown,
        ui_categorical_feature_split_dropdown,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Numerical Feature Exploration
    """)
    return


@app.cell
def _(categorical_features, mo):
    ui_box_ages_dropdown = mo.ui.dropdown(["business_age_years", "owner_age"], value="business_age_years", allow_select_none=False)
    ui_box_monetary_dropdown = mo.ui.dropdown(["business_expenses","business_turnover","personal_income"], value="business_expenses", allow_select_none=False)
    ui_box_country_dropdown = mo.ui.dropdown(["malawi", "lesotho", "zimbabwe", "eswatini"], value="eswatini", allow_select_none=False)
    ui_box_categorical_dropdown = mo.ui.dropdown(categorical_features + ["Target"], value="Target", allow_select_none=False)
    return (
        ui_box_ages_dropdown,
        ui_box_categorical_dropdown,
        ui_box_country_dropdown,
        ui_box_monetary_dropdown,
    )


@app.cell
def _(
    cleaned_train_df,
    mo,
    px,
    ui_box_ages_dropdown,
    ui_box_categorical_dropdown,
):
    _fig = px.box(
        cleaned_train_df,
        x=ui_box_categorical_dropdown.value,
        y=ui_box_ages_dropdown.value,
    )

    mo.vstack([
        ui_box_ages_dropdown,
        ui_box_categorical_dropdown,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell
def _(
    cleaned_train_df,
    mo,
    px,
    ui_box_categorical_dropdown,
    ui_box_country_dropdown,
    ui_box_monetary_dropdown,
):
    _fig = px.box(
        cleaned_train_df[cleaned_train_df["country"] == ui_box_country_dropdown.value],
        x=ui_box_categorical_dropdown.value,
        y=ui_box_monetary_dropdown.value,
    )

    mo.vstack([
        ui_box_country_dropdown,
        ui_box_monetary_dropdown,
        ui_box_categorical_dropdown,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell
def _(cleaned_train_df):
    cleaned_train_df[cleaned_train_df["country"] == "zimbabwe"].sort_values("personal_income", ascending=False)
    return


@app.cell
def _(cleaned_test_df, cleaned_train_df):
    cleaned_train_df.to_csv("../data/cleaned_train.csv")
    cleaned_test_df.to_csv("../data/cleaned_test.csv")
    return


if __name__ == "__main__":
    app.run()
