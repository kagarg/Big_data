from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore", category=FutureWarning)
matplotlib.use("Agg")
sns.set_theme(style="whitegrid", palette="Set2")


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "whoop_fitness_dataset_100k.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_PATH = OUT_DIR / "trained_linear_regression_model.joblib"
REPORT_PATH = OUT_DIR / "report_recovery_linear_regression.docx"
TARGET = "recovery_score"
RANDOM_STATE = 42
ACTIVITY_PCA_FEATURES = [
    "activity_duration_min",
    "activity_strain",
    "avg_heart_rate",
    "max_heart_rate",
    "activity_calories",
    "hr_zone_1_min",
    "hr_zone_2_min",
    "hr_zone_3_min",
    "hr_zone_4_min",
    "hr_zone_5_min",
]
SLEEP_PCA_FEATURES = [
    "sleep_hours",
    "sleep_efficiency",
    "light_sleep_hours",
    "rem_sleep_hours",
    "deep_sleep_hours",
]


def ensure_dirs() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    TABLE_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def preprocess_for_analysis(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["workout_time_of_day"] = result["workout_time_of_day"].fillna("No workout")
    result["month"] = result["date"].dt.month_name()
    result["hrv_delta"] = result["hrv"] - result["hrv_baseline"]
    result["rhr_delta"] = result["resting_heart_rate"] - result["rhr_baseline"]
    return result


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.select_dtypes(include=["object", "string", "category"]).columns
        if col not in {"user_id"}
    ]


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=True, encoding="utf-8-sig")
    return path


def save_current_fig(name: str) -> Path:
    path = FIG_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return path


def five_number_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    summary = df[cols].quantile([0, 0.25, 0.5, 0.75, 1]).T
    summary.columns = ["min", "q1", "median", "q3", "max"]
    return summary.round(3)


def distribution_parameters(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        x = df[col].dropna()
        rows.append(
            {
                "feature": col,
                "mean": x.mean(),
                "variance": x.var(ddof=1),
                "std": x.std(ddof=1),
                "skew": x.skew(),
                "kurtosis": x.kurtosis(),
            }
        )
    return pd.DataFrame(rows).set_index("feature").round(3)


def iqr_outliers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        if df[col].nunique(dropna=True) <= 2:
            continue
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append(
            {
                "feature": col,
                "lower_bound": lower,
                "upper_bound": upper,
                "outliers": count,
                "outlier_share": count / len(df),
            }
        )
    return pd.DataFrame(rows).set_index("feature").sort_values(
        "outlier_share", ascending=False
    ).round(4)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.empty:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n == 0:
        return 0.0
    r, k = table.shape
    phi2 = chi2 / n
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(kcorr - 1, rcorr - 1)
    return float(math.sqrt(phi2corr / denominator)) if denominator > 0 else 0.0


def cramers_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            matrix.loc[a, b] = 1.0 if a == b else cramers_v(df[a], df[b])
    return matrix.round(3)


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected = expected.dropna()
    actual = actual.dropna()
    if expected.empty or actual.empty:
        return np.nan
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(expected.min(), expected.max(), bins + 1)
    if len(np.unique(edges)) < 3:
        return 0.0
    expected_counts = np.histogram(expected, bins=edges)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=edges)[0] / len(actual)
    expected_counts = np.clip(expected_counts, 1e-6, None)
    actual_counts = np.clip(actual_counts, 1e-6, None)
    return float(np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts)))


def figure_numeric_distributions(df: pd.DataFrame, cols: list[str]) -> Path:
    selected = cols[:16]
    rows = math.ceil(len(selected) / 4)
    plt.figure(figsize=(16, rows * 3.2))
    for i, col in enumerate(selected, 1):
        ax = plt.subplot(rows, 4, i)
        sns.histplot(df[col], kde=True, bins=35, ax=ax, color="#4C78A8")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    return save_current_fig("01_numeric_distributions")


def figure_more_numeric_distributions(df: pd.DataFrame, cols: list[str]) -> Path:
    selected = cols[16:32]
    rows = math.ceil(len(selected) / 4)
    plt.figure(figsize=(16, rows * 3.2))
    for i, col in enumerate(selected, 1):
        ax = plt.subplot(rows, 4, i)
        sns.histplot(df[col], kde=True, bins=35, ax=ax, color="#72B7B2")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    return save_current_fig("02_numeric_distributions_extra")


def figure_boxplots(df: pd.DataFrame, cols: list[str]) -> Path:
    selected = [
        TARGET,
        "hrv",
        "resting_heart_rate",
        "sleep_hours",
        "sleep_efficiency",
        "day_strain",
        "calories_burned",
        "activity_strain",
    ]
    selected = [c for c in selected if c in cols]
    scaled = df[selected].copy()
    scaled = (scaled - scaled.mean()) / scaled.std(ddof=0)
    plt.figure(figsize=(14, 6))
    sns.boxplot(data=scaled, orient="h", color="#F58518")
    plt.title("Стандартизованные boxplot ключевых числовых признаков")
    plt.xlabel("z-score")
    return save_current_fig("03_boxplots_key_numeric")


def figure_qq_target(df: pd.DataFrame) -> Path:
    plt.figure(figsize=(7, 6))
    stats.probplot(df[TARGET], dist="norm", plot=plt)
    plt.title("QQ-plot recovery_score")
    return save_current_fig("04_qq_recovery_score")


def figure_target_relationships(df: pd.DataFrame) -> Path:
    selected = ["hrv", "resting_heart_rate", "day_strain", "sleep_hours"]
    plt.figure(figsize=(14, 10))
    sample = df.sample(n=min(4000, len(df)), random_state=RANDOM_STATE)
    for i, col in enumerate(selected, 1):
        ax = plt.subplot(2, 2, i)
        sns.regplot(
            data=sample,
            x=col,
            y=TARGET,
            scatter_kws={"alpha": 0.18, "s": 10},
            line_kws={"color": "#E45756"},
            ax=ax,
        )
        ax.set_title(f"{TARGET} и {col}")
    return save_current_fig("05_target_relationships")


def figure_pairplot(df: pd.DataFrame) -> Path:
    selected = [TARGET, "hrv", "resting_heart_rate", "day_strain", "sleep_hours"]
    sample = df[selected].sample(n=min(1500, len(df)), random_state=RANDOM_STATE)
    g = sns.pairplot(sample, diag_kind="hist", corner=True, plot_kws={"alpha": 0.25, "s": 12})
    g.fig.suptitle("Pairplot ключевых признаков", y=1.02)
    path = FIG_DIR / "06_pairplot_key_features.png"
    g.savefig(path, dpi=180, bbox_inches="tight")
    plt.close("all")
    return path


def figure_correlation(df: pd.DataFrame, cols: list[str]) -> Path:
    corr = df[cols].corr(numeric_only=True)
    plt.figure(figsize=(16, 12))
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.2, cbar_kws={"shrink": 0.75})
    plt.title("Корреляционная матрица числовых признаков")
    return save_current_fig("07_numeric_correlation")


def figure_categorical_counts(df: pd.DataFrame) -> Path:
    selected = ["gender", "fitness_level", "primary_sport", "activity_type", "workout_time_of_day"]
    plt.figure(figsize=(16, 12))
    for i, col in enumerate(selected, 1):
        ax = plt.subplot(3, 2, i)
        order = df[col].value_counts().index
        sns.countplot(data=df, y=col, order=order, ax=ax, color="#54A24B")
        ax.set_title(col)
        ax.set_xlabel("Количество")
        ax.set_ylabel("")
    return save_current_fig("08_categorical_counts")


def figure_categorical_boxplots(df: pd.DataFrame) -> Path:
    selected = ["gender", "fitness_level", "primary_sport", "activity_type"]
    plt.figure(figsize=(16, 12))
    for i, col in enumerate(selected, 1):
        ax = plt.subplot(2, 2, i)
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax, color="#B279A2")
        ax.set_title(f"{TARGET} по {col}")
        ax.set_xlabel(TARGET)
        ax.set_ylabel("")
    return save_current_fig("09_categorical_target_boxplots")


def figure_cramers_v(matrix: pd.DataFrame) -> Path:
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("Матрица Крамера V для категориальных признаков")
    return save_current_fig("10_cramers_v")


def run_pca(df: pd.DataFrame) -> tuple[pd.DataFrame, Path, Path, Path]:
    pca_features = ACTIVITY_PCA_FEATURES + SLEEP_PCA_FEATURES
    pca_features = [col for col in pca_features if col in df.columns]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[pca_features])
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled)
    pca_df = pd.DataFrame(components, columns=["pc1", "pc2", "pc3"])
    pca_df[TARGET] = df[TARGET].to_numpy()
    explained = pd.DataFrame(
        {
            "component": ["pc1", "pc2", "pc3"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    ).set_index("component")

    plt.figure(figsize=(7, 5))
    sns.barplot(
        x=explained.index,
        y=explained["explained_variance_ratio"],
        color="#4C78A8",
    )
    plt.ylim(0, 1)
    plt.title("Доля объясненной дисперсии PCA")
    plt.ylabel("Доля дисперсии")
    explained_path = save_current_fig("11_pca_explained_variance")

    sample = pca_df.sample(n=min(5000, len(pca_df)), random_state=RANDOM_STATE)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        sample["pc1"],
        sample["pc2"],
        c=sample[TARGET],
        cmap="viridis",
        s=10,
        alpha=0.55,
    )
    plt.colorbar(scatter, label=TARGET)
    plt.title("Проекция объектов на первые две главные компоненты")
    plt.xlabel("pc1")
    plt.ylabel("pc2")
    scatter_path = save_current_fig("12_pca_scatter")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter_3d = ax.scatter(
        sample["pc1"],
        sample["pc2"],
        sample["pc3"],
        c=sample[TARGET],
        cmap="viridis",
        s=8,
        alpha=0.45,
    )
    fig.colorbar(scatter_3d, ax=ax, label=TARGET, shrink=0.75)
    ax.set_title("Проекция объектов на первые три главные компоненты")
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.set_zlabel("pc3")
    scatter_3d_path = save_current_fig("13_pca_scatter_3d")

    return explained.round(4), explained_path, scatter_path, scatter_3d_path


def make_samples(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    random_sample = df.sample(frac=0.30, random_state=RANDOM_STATE)
    _, stratified_sample = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["fitness_level"],
    )
    return df, random_sample, stratified_sample


def compare_samples(
    population: pd.DataFrame, random_sample: pd.DataFrame, stratified_sample: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    key_numeric = [
        TARGET,
        "hrv",
        "resting_heart_rate",
        "sleep_hours",
        "day_strain",
        "calories_burned",
    ]
    rows = []
    for col in key_numeric:
        rows.extend(
            [
                {
                    "feature": col,
                    "dataset": "population",
                    "mean": population[col].mean(),
                    "std": population[col].std(ddof=1),
                    "median": population[col].median(),
                    "psi": 0.0,
                },
                {
                    "feature": col,
                    "dataset": "random_30",
                    "mean": random_sample[col].mean(),
                    "std": random_sample[col].std(ddof=1),
                    "median": random_sample[col].median(),
                    "psi": population_stability_index(population[col], random_sample[col]),
                },
                {
                    "feature": col,
                    "dataset": "stratified_30",
                    "mean": stratified_sample[col].mean(),
                    "std": stratified_sample[col].std(ddof=1),
                    "median": stratified_sample[col].median(),
                    "psi": population_stability_index(population[col], stratified_sample[col]),
                },
            ]
        )
    numeric_compare = pd.DataFrame(rows).round(4)

    dist = pd.concat(
        [
            population["fitness_level"].value_counts(normalize=True).rename("population"),
            random_sample["fitness_level"].value_counts(normalize=True).rename("random_30"),
            stratified_sample["fitness_level"].value_counts(normalize=True).rename("stratified_30"),
        ],
        axis=1,
    ).fillna(0)
    dist = (dist * 100).round(2)

    plt.figure(figsize=(10, 6))
    plot_df = numeric_compare[numeric_compare["feature"] == TARGET]
    sns.barplot(data=plot_df, x="dataset", y="mean", color="#F58518")
    plt.title("Средний recovery_score в генеральной совокупности и выборках")
    plt.ylabel("Средний recovery_score")
    plt.xlabel("")
    fig_path = save_current_fig("13_sampling_target_mean")
    return numeric_compare, dist, fig_path


def model_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], list[str]]:
    drop_cols = {
        TARGET,
        "user_id",
        "date",
        "sleep_performance",
        "hrv_baseline",
        "rhr_baseline",
        "month",
    }
    activity_pca = [col for col in ACTIVITY_PCA_FEATURES if col in df.columns]
    sleep_pca = [col for col in SLEEP_PCA_FEATURES if col in df.columns]
    pca_source_cols = set(activity_pca + sleep_pca)
    features = [col for col in df.columns if col not in drop_cols and col not in pca_source_cols]
    numeric = [col for col in features if pd.api.types.is_numeric_dtype(df[col])]
    categorical = [col for col in features if col not in numeric]
    return numeric, categorical, activity_pca, sleep_pca


def build_model(
    numeric: list[str],
    categorical: list[str],
    activity_pca: list[str],
    sleep_pca: list[str],
) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="No workout")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    activity_pca_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=1, random_state=RANDOM_STATE)),
        ]
    )
    sleep_pca_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=1, random_state=RANDOM_STATE)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("activity_pca", activity_pca_pipe, activity_pca),
            ("sleep_pca", sleep_pca_pipe, sleep_pca),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )


def train_linear_model(df: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, Path, Path, Path]:
    numeric, categorical, activity_pca, sleep_pca = model_columns(df)
    features = numeric + categorical + activity_pca + sleep_pca
    x = df[features]
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = build_model(numeric, categorical, activity_pca, sleep_pca)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)

    metrics = pd.DataFrame(
        [
            {
                "model": "LinearRegression",
                "n_train": len(x_train),
                "n_test": len(x_test),
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                "R2": r2_score(y_test, pred),
            }
        ]
    ).round(4)

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": model.named_steps["model"].coef_,
        }
    )
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False)

    joblib.dump(model, MODEL_PATH)
    (OUT_DIR / "model_features.json").write_text(
        json.dumps(
            {
                "numeric": numeric,
                "activity_pca": activity_pca,
                "sleep_pca": sleep_pca,
                "categorical": categorical,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    metrics.to_csv(OUT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
    coefficients.to_csv(OUT_DIR / "linear_regression_coefficients.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"actual": y_test, "predicted": pred, "residual": y_test - pred}).head(1000).to_csv(
        OUT_DIR / "predictions_sample.csv", index=False, encoding="utf-8-sig"
    )

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_test, y=pred, alpha=0.25, s=14, color="#4C78A8")
    low = min(y_test.min(), pred.min())
    high = max(y_test.max(), pred.max())
    plt.plot([low, high], [low, high], color="#E45756", linewidth=2)
    plt.title("Фактический и прогнозный recovery_score")
    plt.xlabel("Фактическое значение")
    plt.ylabel("Прогноз")
    pred_path = save_current_fig("14_model_actual_vs_predicted")

    plt.figure(figsize=(8, 5))
    sns.histplot(y_test - pred, kde=True, bins=40, color="#72B7B2")
    plt.title("Распределение остатков линейной регрессии")
    plt.xlabel("Остаток")
    resid_path = save_current_fig("15_model_residuals")

    top = coefficients.head(20).copy()
    top["feature"] = top["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    plt.figure(figsize=(10, 8))
    sns.barplot(data=top, x="coefficient", y="feature", color="#F58518")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("20 наиболее заметных коэффициентов линейной регрессии")
    coef_path = save_current_fig("16_model_coefficients")
    return model, metrics, coefficients, pred_path, resid_path, coef_path


def add_table_to_doc(doc: Document, df: pd.DataFrame, title: str, max_rows: int = 20) -> None:
    doc.add_paragraph(title, style="Caption")
    view = df.copy()
    if isinstance(view.index, pd.MultiIndex) or view.index.name is not None or not isinstance(view.index, pd.RangeIndex):
        view = view.reset_index()
    view = view.head(max_rows)
    table = doc.add_table(rows=1, cols=len(view.columns))
    table.style = "Table Grid"
    for i, col in enumerate(view.columns):
        table.rows[0].cells[i].text = str(col)
    for _, row in view.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            if isinstance(value, float):
                text = f"{value:.4f}"
            else:
                text = str(value)
            cells[i].text = text


def add_picture_with_caption(doc: Document, path: Path, caption: str, conclusion: str) -> None:
    doc.add_picture(str(path), width=Inches(6.4))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(caption, style="Caption")
    doc.add_paragraph(conclusion)


def group_target_summary(df: pd.DataFrame, col: str) -> str:
    means = df.groupby(col, observed=True)[TARGET].mean().sort_values(ascending=False)
    top = means.index[0]
    bottom = means.index[-1]
    return (
        f"Наибольшее среднее значение {TARGET} наблюдается для категории '{top}' "
        f"({means.iloc[0]:.2f}), наименьшее - для '{bottom}' ({means.iloc[-1]:.2f})."
    )


def build_report(
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
    stats_tables: dict[str, pd.DataFrame],
    figures: dict[str, Path],
    pca_explained: pd.DataFrame,
    sample_compare: pd.DataFrame,
    sample_dist: pd.DataFrame,
    metrics: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> None:
    doc = Document()
    doc.add_heading(
        "Прогнозирование уровня восстановления спортсмена на основании данных биометрии",
        level=0,
    )
    doc.add_paragraph("Метод: линейная регрессия.")
    doc.add_paragraph(f"Датасет: {DATA_PATH.name}. Количество наблюдений: {len(raw_df)}, признаков: {raw_df.shape[1]}.")

    doc.add_heading("Цель работы", level=1)
    doc.add_paragraph(
        "Разработать и обосновать модель линейной регрессии для прогнозирования показателя "
        "recovery_score на основе физиологических, поведенческих и тренировочных данных спортсмена."
    )

    doc.add_heading("Задачи работы", level=1)
    for item in [
        "Провести разведочный анализ данных и описать структуру признаков.",
        "Оценить пропуски, выбросы, распределения и взаимосвязи признаков.",
        "Рассмотреть категориальные признаки и сокращение размерности методом главных компонент.",
        "Сформировать 30% выборки случайным и стратифицированным отбором и сравнить их с генеральной совокупностью.",
        "Обучить модель линейной регрессии, оценить качество и сохранить обученный пайплайн.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("Разведывательный анализ", level=1)
    doc.add_paragraph(
        "Датасет содержит ежедневные наблюдения по пользователям WHOOP: демографические признаки, "
        "параметры сна, вариабельность сердечного ритма, пульс в покое, нагрузку за день и показатели тренировок. "
        "Целевая переменная recovery_score является числовой и принимает значения от 5 до 100."
    )
    add_table_to_doc(doc, stats_tables["dtypes"], "Таблица 1 - типы признаков и количество пропусков", 45)
    add_table_to_doc(doc, stats_tables["describe"], "Таблица 2 - основные статистики числовых признаков", 35)
    add_table_to_doc(doc, stats_tables["five"], "Таблица 3 - five-summary statistics", 35)
    add_table_to_doc(doc, stats_tables["distribution"], "Таблица 4 - параметры распределений", 35)

    missing_count = int(raw_df["workout_time_of_day"].isna().sum())
    missing_share = missing_count / len(raw_df) * 100
    doc.add_paragraph(
        f"Пропуски обнаружены только в признаке workout_time_of_day: {missing_count} наблюдений "
        f"({missing_share:.2f}% выборки). Эти пропуски связаны с днями без тренировки, поэтому замена модой "
        "исказила бы структуру данных. Для анализа и модели пропуски заменены отдельной категорией No workout."
    )
    add_table_to_doc(doc, stats_tables["missing_effect"], "Таблица 5 - recovery_score для строк с пропущенным временем тренировки", 10)

    add_picture_with_caption(
        doc,
        figures["numeric_dist_1"],
        "Рисунок 1 - распределения числовых признаков",
        "Графики показывают смешанный характер распределений: recovery_score сосредоточен около 60-80, "
        "часть физиологических признаков близка к нормальному распределению, а тренировочные признаки имеют "
        "много нулевых значений из-за дней отдыха.",
    )
    add_picture_with_caption(
        doc,
        figures["numeric_dist_2"],
        "Рисунок 2 - распределения дополнительных числовых признаков",
        "Признаки зон пульса и активности имеют выраженную асимметрию и нулевые значения. Это ожидаемо, "
        "поскольку не каждый день содержит тренировочную активность.",
    )
    add_picture_with_caption(
        doc,
        figures["boxplots"],
        "Рисунок 3 - boxplot ключевых числовых признаков",
        "Диаграммы размаха выявляют нетипичные значения прежде всего в физиологических и нагрузочных признаках. "
        "Большинство таких значений выглядят реалистичными для спортивной биометрии, поэтому они сохранены.",
    )
    add_table_to_doc(doc, stats_tables["outliers"], "Таблица 6 - оценка выбросов методом IQR", 20)
    doc.add_paragraph(
        "Выбросы не удалялись: линейная модель обучается после стандартизации числовых признаков, а экстремальные "
        "значения HRV, пульса и нагрузки могут быть содержательными сигналами восстановления."
    )
    add_picture_with_caption(
        doc,
        figures["qq"],
        "Рисунок 4 - QQ-plot recovery_score",
        "QQ-plot показывает отклонение хвостов от нормального распределения. Для линейной регрессии это не запрещает "
        "обучение, но означает, что ошибки на крайних значениях recovery_score могут быть выше.",
    )
    add_picture_with_caption(
        doc,
        figures["relationships"],
        "Рисунок 5 - зависимость recovery_score от ключевых числовых признаков",
        "Наиболее заметные линейные тенденции: положительная связь с hrv и отрицательная связь с resting_heart_rate. "
        "Связи со сном и дневной нагрузкой слабее, поэтому качество модели зависит от комбинации признаков.",
    )
    add_picture_with_caption(
        doc,
        figures["pairplot"],
        "Рисунок 6 - pairplot ключевых признаков",
        "Pairplot подтверждает отсутствие одного доминирующего признака. Облака точек перекрываются, следовательно "
        "линейная регрессия должна использовать совместный вклад нескольких переменных.",
    )
    add_picture_with_caption(
        doc,
        figures["corr"],
        "Рисунок 7 - корреляционная матрица числовых признаков",
        "Матрица показывает группы сильно связанных тренировочных признаков: длительность, strain, калории и зоны пульса. "
        "С recovery_score сильной одиночной корреляции нет; максимальные связи наблюдаются у hrv и resting_heart_rate.",
    )
    add_picture_with_caption(
        doc,
        figures["cat_counts"],
        "Рисунок 8 - распределение категориальных признаков",
        "Категориальные признаки достаточно разнообразны. Отдельная категория No workout занимает большую долю, "
        "что подтверждает необходимость не скрывать пропуски заменой модой.",
    )
    add_picture_with_caption(
        doc,
        figures["cat_box"],
        "Рисунок 9 - recovery_score по категориальным признакам",
        "Диаграммы размаха показывают различия между группами, однако внутри каждой группы разброс остается большим. "
        + group_target_summary(df, "fitness_level"),
    )
    add_picture_with_caption(
        doc,
        figures["cramers"],
        "Рисунок 10 - матрица Крамера V",
        "Матрица Крамера V показывает взаимосвязи между категориальными признаками. Наиболее интерпретируемая связь "
        "ожидаемо возникает между типом активности и временем тренировки/днем без тренировки.",
    )

    doc.add_heading("Сокращение размерности данных и категориальные признаки", level=1)
    doc.add_paragraph(
        "Для группы связанных показателей сна и тренировочной активности применен PCA с тремя главными компонентами. "
        "Метод полезен для визуального анализа; в финальной линейной регрессии связанные признаки активности и сна "
        "обрабатываются PCA внутри пайплайна, чтобы снизить мультиколлинеарность. Остальные прямые биометрические "
        "признаки оставлены в исходном виде."
    )
    add_table_to_doc(doc, pca_explained, "Таблица 7 - объясненная дисперсия PCA", 5)
    add_picture_with_caption(
        doc,
        figures["pca_explained"],
        "Рисунок 11 - доля объясненной дисперсии PCA",
        "Первая компонента описывает основную долю изменчивости связанных тренировочных и сонных признаков, "
        "а третья компонента добавляет заметную часть информации. Даже трех компонент недостаточно, чтобы полностью "
        "заменить исходные признаки без потери информации.",
    )
    add_picture_with_caption(
        doc,
        figures["pca_scatter"],
        "Рисунок 12 - проекция на первые две главные компоненты",
        "На плоскости первых компонент нет четкого разделения объектов по recovery_score. Это подтверждает, "
        "что PCA лучше использовать как инструмент визуализации, а не как единственную основу модели.",
    )
    add_picture_with_caption(
        doc,
        figures["pca_scatter_3d"],
        "Рисунок 13 - проекция на первые три главные компоненты",
        "Добавление pc3 повышает суммарную объясненную дисперсию и позволяет увидеть дополнительное направление "
        "изменчивости данных. При этом четкого разделения recovery_score в пространстве компонент все равно нет, "
        "поэтому для прогноза важна последующая регрессионная модель.",
    )
    doc.add_paragraph(
        "Категориальные признаки в модели обработаны через OneHotEncoder. Такой подход подходит для линейной регрессии, "
        "поскольку переводит категории в числовые бинарные индикаторы без навязывания искусственного порядка."
    )

    doc.add_heading("Семплирование данных", level=1)
    doc.add_paragraph(
        "Были сформированы две выборки размером 30% от генеральной совокупности: случайная и стратифицированная "
        "по fitness_level. Стратификация выбрана, потому что уровень подготовки связан со спортивной биометрией "
        "и должен сохраняться в подвыборке."
    )
    add_table_to_doc(doc, sample_compare, "Таблица 8 - сравнение числовых характеристик генеральной совокупности и выборок", 60)
    add_table_to_doc(doc, sample_dist, "Таблица 9 - доли fitness_level в генеральной совокупности и выборках, %", 10)
    add_picture_with_caption(
        doc,
        figures["sampling"],
        "Рисунок 14 - средний recovery_score в генеральной совокупности и выборках",
        "Средние значения recovery_score почти совпадают. Стратифицированная выборка лучше сохраняет структуру "
        "fitness_level, а случайная выборка также близка к генеральной совокупности из-за большого объема данных.",
    )

    doc.add_heading("Обучение линейной регрессии", level=1)
    doc.add_paragraph(
        "Для обучения использован пайплайн sklearn: медианная замена возможных числовых пропусков, стандартизация "
        "числовых признаков, PCA для групп сна и тренировочной активности, заполнение категориальных пропусков "
        "константой и one-hot кодирование категорий. Из признаков исключены user_id и date как идентификаторы, "
        "sleep_performance как константный признак, а baseline-показатели HRV и пульса заменены на отклонения "
        "hrv_delta и rhr_delta."
    )
    add_table_to_doc(doc, metrics, "Таблица 10 - качество модели линейной регрессии", 5)
    add_picture_with_caption(
        doc,
        figures["pred"],
        "Рисунок 15 - фактические и прогнозные значения",
        "Точки сосредоточены вокруг диагонали, но заметен разброс. Это означает, что линейная модель улавливает "
        "общую тенденцию восстановления, но не объясняет всю индивидуальную вариативность спортсменов.",
    )
    add_picture_with_caption(
        doc,
        figures["resid"],
        "Рисунок 16 - распределение остатков",
        "Остатки распределены вокруг нуля. Наличие широких хвостов соответствует выводам QQ-plot и говорит о том, "
        "что крайние значения recovery_score прогнозируются сложнее.",
    )
    add_picture_with_caption(
        doc,
        figures["coef"],
        "Рисунок 17 - основные коэффициенты модели",
        "Крупные по модулю коэффициенты показывают признаки с наиболее заметным вкладом после стандартизации и "
        "one-hot кодирования. Знак коэффициента показывает направление связи с прогнозом recovery_score.",
    )
    coef_view = coefficients.head(20).copy()
    coef_view["feature"] = coef_view["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    add_table_to_doc(doc, coef_view, "Таблица 11 - 20 крупнейших коэффициентов по модулю", 20)

    doc.add_heading("Результаты", level=1)
    metric = metrics.iloc[0]
    for item in [
        "Выполнен полный разведочный анализ данных: описаны признаки, распределения, пропуски, выбросы, корреляции и категориальные зависимости.",
        "Пропуски в workout_time_of_day обработаны как содержательная категория No workout, поскольку они соответствуют дням без тренировки.",
        "Проведено сокращение размерности методом PCA для визуальной оценки связанных признаков сна и активности.",
        "Сформированы и сравнены случайная и стратифицированная 30% выборки; обе близки к генеральной совокупности, стратифицированная лучше сохраняет fitness_level.",
        f"Обучена и сохранена модель линейной регрессии: MAE = {metric['MAE']:.3f}, RMSE = {metric['RMSE']:.3f}, R2 = {metric['R2']:.3f}.",
        f"Обученный пайплайн сохранен в файл {MODEL_PATH.name}; он включает предобработку признаков и саму модель.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.save(REPORT_PATH)


def main() -> None:
    ensure_dirs()
    raw_df = load_data()
    df = preprocess_for_analysis(raw_df)
    nums = numeric_columns(df)
    cats = categorical_columns(df)

    dtypes = pd.DataFrame(
        {
            "dtype": raw_df.dtypes.astype(str),
            "missing": raw_df.isna().sum(),
            "missing_share": raw_df.isna().mean().round(4),
            "unique": raw_df.nunique(dropna=True),
        }
    )
    describe = df[nums].describe().T.round(3)
    five = five_number_summary(df, nums)
    distribution = distribution_parameters(df, nums)
    outliers = iqr_outliers(df, nums)
    missing_effect = (
        raw_df.assign(workout_time_missing=raw_df["workout_time_of_day"].isna())
        .groupby("workout_time_missing")[TARGET]
        .agg(["count", "mean", "median", "std"])
        .round(3)
    )

    save_table(dtypes, "01_dtypes_missing")
    save_table(describe, "02_describe_numeric")
    save_table(five, "03_five_number_summary")
    save_table(distribution, "04_distribution_parameters")
    save_table(outliers, "05_iqr_outliers")
    save_table(missing_effect, "06_missing_effect")

    cat_for_cramer = [
        "day_of_week",
        "gender",
        "fitness_level",
        "primary_sport",
        "activity_type",
        "workout_time_of_day",
    ]
    cramer = cramers_matrix(df, cat_for_cramer)
    save_table(cramer, "07_cramers_v")

    figures = {
        "numeric_dist_1": figure_numeric_distributions(df, nums),
        "numeric_dist_2": figure_more_numeric_distributions(df, nums),
        "boxplots": figure_boxplots(df, nums),
        "qq": figure_qq_target(df),
        "relationships": figure_target_relationships(df),
        "pairplot": figure_pairplot(df),
        "corr": figure_correlation(df, nums),
        "cat_counts": figure_categorical_counts(df),
        "cat_box": figure_categorical_boxplots(df),
        "cramers": figure_cramers_v(cramer),
    }

    pca_explained, pca_explained_path, pca_scatter_path, pca_scatter_3d_path = run_pca(df)
    figures["pca_explained"] = pca_explained_path
    figures["pca_scatter"] = pca_scatter_path
    figures["pca_scatter_3d"] = pca_scatter_3d_path
    save_table(pca_explained, "08_pca_explained")

    population, random_sample, stratified_sample = make_samples(df)
    sample_compare, sample_dist, sampling_fig = compare_samples(
        population, random_sample, stratified_sample
    )
    save_table(sample_compare, "09_sampling_numeric_compare")
    save_table(sample_dist, "10_sampling_fitness_level_distribution")
    figures["sampling"] = sampling_fig

    _, metrics, coefficients, pred_path, resid_path, coef_path = train_linear_model(df)
    figures["pred"] = pred_path
    figures["resid"] = resid_path
    figures["coef"] = coef_path

    stats_tables = {
        "dtypes": dtypes,
        "describe": describe,
        "five": five,
        "distribution": distribution,
        "outliers": outliers,
        "missing_effect": missing_effect,
    }
    build_report(
        raw_df=raw_df,
        df=df,
        stats_tables=stats_tables,
        figures=figures,
        pca_explained=pca_explained,
        sample_compare=sample_compare,
        sample_dist=sample_dist,
        metrics=metrics,
        coefficients=coefficients,
    )

    print("Готово.")
    print(f"Отчет: {REPORT_PATH}")
    print(f"Модель: {MODEL_PATH}")
    print(f"Метрики: {OUT_DIR / 'model_metrics.csv'}")
    print(f"Графики: {FIG_DIR}")


if __name__ == "__main__":
    main()
