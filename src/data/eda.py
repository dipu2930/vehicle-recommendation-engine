
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED = PROJECT_ROOT / "data" / "processed"
EDA_OUTPUT = PROJECT_ROOT / "reports" / "eda"

EDA_OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATASETS
# ==========================================

def load_processed_datasets():

    automobile = pd.read_csv(
        PROCESSED / "automobile_clean.csv"
    )

    car_evaluation = pd.read_csv(
        PROCESSED / "car_evaluation_clean.csv"
    )

    auto_mpg = pd.read_csv(
        PROCESSED / "auto_mpg_clean.csv"
    )

    return {
        "automobile": automobile,
        "car_evaluation": car_evaluation,
        "auto_mpg": auto_mpg
    }


# ==========================================
# 3. GENERAL DATASET OVERVIEW
# ==========================================

def dataset_overview(name, df):

    print("\n" + "=" * 55)
    print(f"EDA OVERVIEW: {name.upper()}")
    print("=" * 55)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Information:")
    print(df.info())

    print("\nStatistical Summary:")
    print(df.describe(include="all").T)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())


# ==========================================
# 4. SAVE NUMERICAL SUMMARIES
# ==========================================

def save_numerical_summary(name, df):

    summary = df.describe().T

    summary.to_csv(
        EDA_OUTPUT / f"{name}_summary.csv"
    )


# ==========================================
# 5. AUTOMOBILE DATASET EDA
# ==========================================

def analyze_automobile(auto):

    print("\n\nAUTOMOBILE DATASET ANALYSIS")

    dataset_overview("automobile", auto)

    save_numerical_summary("automobile", auto)

    # Exclude records without target prices
    price_data = auto.dropna(subset=["price"]).copy()

    print("\nRecords available for price analysis:",
          len(price_data))

    print("\nAverage Vehicle Price:",
          round(price_data["price"].mean(), 2))

    print("Median Vehicle Price:",
          round(price_data["price"].median(), 2))

    print("Most Expensive Vehicle:",
          price_data.loc[price_data["price"].idxmax(), "make"])

    print("Least Expensive Vehicle:",
          price_data.loc[price_data["price"].idxmin(), "make"])


    # --------------------------------------
    # 1. PRICE DISTRIBUTION
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        price_data["price"],
        bins=25,
        edgecolor="black"
    )

    plt.title("Automobile Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Number of Vehicles")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "automobile_price_distribution.png"
    )

    plt.close()


    # --------------------------------------
    # 2. PRICE BY MANUFACTURER
    # --------------------------------------

    top_makes = (
        price_data["make"]
        .value_counts()
        .head(12)
        .index
    )

    brand_data = price_data[
        price_data["make"].isin(top_makes)
    ]

    plt.figure(figsize=(12, 6))

    brand_data.boxplot(
        column="price",
        by="make",
        rot=45
    )

    plt.title("Price Distribution by Manufacturer")
    plt.suptitle("")
    plt.xlabel("Manufacturer")
    plt.ylabel("Price")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "automobile_price_by_make.png"
    )

    plt.close()


    # --------------------------------------
    # 3. HORSEPOWER VS PRICE
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.scatter(
        price_data["horsepower"],
        price_data["price"],
        alpha=0.6
    )

    plt.title("Horsepower vs Automobile Price")
    plt.xlabel("Horsepower")
    plt.ylabel("Price")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "horsepower_vs_price.png"
    )

    plt.close()


    # --------------------------------------
    # 4. ENGINE SIZE VS PRICE
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.scatter(
        price_data["engine-size"],
        price_data["price"],
        alpha=0.6
    )

    plt.title("Engine Size vs Automobile Price")
    plt.xlabel("Engine Size")
    plt.ylabel("Price")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "engine_size_vs_price.png"
    )

    plt.close()


    # --------------------------------------
    # 5. NUMERICAL CORRELATION
    # --------------------------------------

    numerical_data = price_data.select_dtypes(
        include=np.number
    )

    correlation = numerical_data.corr()

    plt.figure(figsize=(14, 10))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Automobile Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "automobile_correlation.png"
    )

    plt.close()


    # --------------------------------------
    # 6. PRICE CORRELATION REPORT
    # --------------------------------------

    price_correlation = (
        correlation["price"]
        .drop("price")
        .sort_values(ascending=False)
    )

    print("\nFeatures Most Positively Correlated with Price:")
    print(price_correlation.head(10))

    print("\nFeatures Most Negatively Correlated with Price:")
    print(price_correlation.tail(10))

    price_correlation.to_csv(
        EDA_OUTPUT / "automobile_price_correlations.csv"
    )


# ==========================================
# 6. CAR EVALUATION DATASET EDA
# ==========================================

def analyze_car_evaluation(car):

    print("\n\nCAR EVALUATION DATASET ANALYSIS")

    dataset_overview("car_evaluation", car)

    save_numerical_summary("car_evaluation", car)

    # --------------------------------------
    # 1. CLASS DISTRIBUTION
    # --------------------------------------

    class_counts = car["class"].value_counts()

    print("\nVehicle Acceptability Distribution:")
    print(class_counts)

    plt.figure(figsize=(8, 5))

    class_counts.plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title("Car Acceptability Class Distribution")
    plt.xlabel("Acceptability Class")
    plt.ylabel("Number of Records")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "car_class_distribution.png"
    )

    plt.close()


    # --------------------------------------
    # 2. CATEGORICAL FEATURE DISTRIBUTIONS
    # --------------------------------------

    categorical_columns = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

    for col in categorical_columns:

        plt.figure(figsize=(8, 5))

        car[col].value_counts().plot(
            kind="bar",
            edgecolor="black"
        )

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Number of Vehicles")

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.savefig(
            EDA_OUTPUT / f"car_{col}_distribution.png"
        )

        plt.close()


    # --------------------------------------
    # 3. SAFETY VS ACCEPTABILITY
    # --------------------------------------

    safety_analysis = pd.crosstab(
        car["safety"],
        car["class"],
        normalize="index"
    ) * 100

    print("\nSafety vs Acceptability (%):")
    print(safety_analysis.round(2))

    safety_analysis.to_csv(
        EDA_OUTPUT / "safety_vs_acceptability.csv"
    )

    safety_analysis.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5)
    )

    plt.title("Safety vs Car Acceptability")
    plt.xlabel("Safety Level")
    plt.ylabel("Percentage")
    plt.xticks(rotation=0)
    plt.legend(title="Class")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "safety_vs_acceptability.png"
    )

    plt.close()


    # --------------------------------------
    # 4. BUYING PRICE VS ACCEPTABILITY
    # --------------------------------------

    buying_analysis = pd.crosstab(
        car["buying"],
        car["class"],
        normalize="index"
    ) * 100

    print("\nBuying Price vs Acceptability (%):")
    print(buying_analysis.round(2))

    buying_analysis.to_csv(
        EDA_OUTPUT / "buying_vs_acceptability.csv"
    )


# ==========================================
# 7. AUTO MPG DATASET EDA
# ==========================================

def analyze_auto_mpg(mpg):

    print("\n\nAUTO MPG DATASET ANALYSIS")

    dataset_overview("auto_mpg", mpg)

    save_numerical_summary("auto_mpg", mpg)


    # --------------------------------------
    # 1. MPG DISTRIBUTION
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.hist(
        mpg["mpg"].dropna(),
        bins=25,
        edgecolor="black"
    )

    plt.title("Fuel Efficiency Distribution")
    plt.xlabel("Miles Per Gallon (MPG)")
    plt.ylabel("Number of Vehicles")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "mpg_distribution.png"
    )

    plt.close()


    # --------------------------------------
    # 2. VEHICLE WEIGHT VS MPG
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.scatter(
        mpg["weight"],
        mpg["mpg"],
        alpha=0.6
    )

    plt.title("Vehicle Weight vs Fuel Efficiency")
    plt.xlabel("Vehicle Weight")
    plt.ylabel("MPG")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "weight_vs_mpg.png"
    )

    plt.close()


    # --------------------------------------
    # 3. HORSEPOWER VS MPG
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    plt.scatter(
        mpg["horsepower"],
        mpg["mpg"],
        alpha=0.6
    )

    plt.title("Horsepower vs Fuel Efficiency")
    plt.xlabel("Horsepower")
    plt.ylabel("MPG")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "horsepower_vs_mpg.png"
    )

    plt.close()


    # --------------------------------------
    # 4. MPG BY VEHICLE ORIGIN
    # --------------------------------------

    plt.figure(figsize=(9, 5))

    mpg.boxplot(
        column="mpg",
        by="origin"
    )

    plt.title("Fuel Efficiency by Vehicle Origin")
    plt.suptitle("")
    plt.xlabel("Origin")
    plt.ylabel("MPG")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "mpg_by_origin.png"
    )

    plt.close()


    # --------------------------------------
    # 5. MPG CORRELATION
    # --------------------------------------

    numerical_data = mpg.select_dtypes(
        include=np.number
    )

    correlation = numerical_data.corr()

    print("\nCorrelation with MPG:")

    mpg_correlation = (
        correlation["mpg"]
        .drop("mpg")
        .sort_values(ascending=False)
    )

    print(mpg_correlation)

    mpg_correlation.to_csv(
        EDA_OUTPUT / "mpg_correlations.csv"
    )


    # --------------------------------------
    # 6. MPG CORRELATION HEATMAP
    # --------------------------------------

    plt.figure(figsize=(10, 7))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Auto MPG Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        EDA_OUTPUT / "mpg_correlation.png"
    )

    plt.close()


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

def main():

    print("\nSTARTING EXPLORATORY DATA ANALYSIS")

    datasets = load_processed_datasets()

    analyze_automobile(
        datasets["automobile"]
    )

    analyze_car_evaluation(
        datasets["car_evaluation"]
    )

    analyze_auto_mpg(
        datasets["auto_mpg"]
    )

    print("\n" + "=" * 55)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("\nEDA reports saved at:")
    print(EDA_OUTPUT)


if __name__ == "__main__":
    main()
