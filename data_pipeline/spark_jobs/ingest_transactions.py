"""
Reads the cleaned BofA transactions CSV, validates against schema,
deduplicates, and writes to Parquet for downstream feature engineering.

Usage:
    python data_pipeline/spark_jobs/ingest_transactions.py \
        --input  data/raw/transactions.csv \
        --output data/processed/transactions
"""

import argparse
import os
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType
)


RAW_SCHEMA = StructType([
    StructField("transaction_id",   StringType(),    False),
    StructField("user_id",          StringType(),    False),
    StructField("transaction_date", StringType(),    False),
    StructField("amount",           DoubleType(),    False),
    StructField("currency",         StringType(),    True),
    StructField("merchant",         StringType(),    True),
    StructField("category",         StringType(),    True),
    StructField("payment_mode",     StringType(),    True),
    StructField("transaction_type", StringType(),    False),
    StructField("description",      StringType(),    True),
])

VALID_CATEGORIES = {
    "Groceries", "Food & Dining", "Transport", "Subscriptions",
    "Shopping", "Bills & Utilities", "Health & Fitness", "Travel",
    "Entertainment", "Education", "Services", "Payment",
    "Fines & Fees", "Government Fees", "Cash", "Transfer", "Other"
}

VALID_TYPES = {"credit", "debit"}


def create_spark_session() -> SparkSession:
    hadoop_home = os.environ.get("HADOOP_HOME", r"C:\hadoop")
    java_opts = (
        f"-Djava.library.path={hadoop_home}\\bin "
        "-Djava.security.manager=allow"
    )
    return (
        SparkSession.builder
        .appName("FinMind-IngestTransactions")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "2g")
        .config("spark.driver.extraJavaOptions", java_opts)
        .config("spark.executor.extraJavaOptions", java_opts)
        .getOrCreate()
    )


def read_csv(spark: SparkSession, input_path: str) -> DataFrame:
    return (
        spark.read
        .schema(RAW_SCHEMA)
        .option("header", True)
        .option("mode", "DROPMALFORMED")
        .csv(input_path)
    )


def validate_and_clean(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """
    Returns (clean_df, rejected_df).
    Rejects rows with null IDs, zero/negative amounts, or invalid transaction_type.
    """
    # Parse transaction_date string → proper timestamp
    df = df.withColumn(
        "transaction_date",
        F.to_timestamp(F.col("transaction_date"), "yyyy-MM-dd HH:mm:ss")
    )

    # Normalise text fields
    df = (
        df
        .withColumn("currency",         F.upper(F.trim(F.col("currency"))))
        .withColumn("category",         F.trim(F.col("category")))
        .withColumn("transaction_type", F.lower(F.trim(F.col("transaction_type"))))
        .withColumn("payment_mode",     F.trim(F.col("payment_mode")))
    )

    # Tag invalid rows so we can split them out
    df = df.withColumn(
        "_invalid_reason",
        F.when(F.col("transaction_id").isNull(), "null transaction_id")
         .when(F.col("user_id").isNull(),        "null user_id")
         .when(F.col("transaction_date").isNull(),"unparseable date")
         .when(F.col("amount") <= 0,             "non-positive amount")
         .when(~F.col("transaction_type").isin(*VALID_TYPES), "invalid transaction_type")
    )

    clean_df    = df.filter(F.col("_invalid_reason").isNull()).drop("_invalid_reason")
    rejected_df = df.filter(F.col("_invalid_reason").isNotNull())

    return clean_df, rejected_df


def deduplicate(df: DataFrame) -> DataFrame:
    """Keep the first occurrence of each transaction_id."""
    return df.dropDuplicates(["transaction_id"])


def write_parquet(df: DataFrame, output_path: str) -> None:
    (
        df.write
        .mode("overwrite")
        .partitionBy("user_id")          # ready for multi-user scale-out
        .parquet(output_path)
    )


def print_summary(df: DataFrame) -> None:
    total = df.count()
    print(f"\n{'='*55}")
    print(f"  Records written : {total}")
    print("  Date range      : ", end="")

    date_range = df.agg(
        F.min("transaction_date").alias("min"),
        F.max("transaction_date").alias("max")
    ).collect()[0]
    print(f"{date_range['min']} → {date_range['max']}")

    print("\n  By category (debits):")
    (
        df.filter(F.col("transaction_type") == "debit")
          .groupBy("category")
          .agg(
              F.count("*").alias("txns"),
              F.round(F.sum("amount"), 2).alias("total_usd")
          )
          .orderBy(F.desc("total_usd"))
          .show(truncate=False)
    )
    print(f"{'='*55}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True,  help="Path to cleaned transactions CSV")
    parser.add_argument("--output", required=True,  help="Output path for Parquet files")
    parser.add_argument("--reject", default=None,   help="Optional path to write rejected rows CSV")
    args = parser.parse_args()

    # On Windows, suppress verbose Spark/Hadoop logs
    os.environ.setdefault("PYSPARK_PYTHON", "python")

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    print(f"\nReading from : {args.input}")
    raw_df = read_csv(spark, args.input)

    print("Validating and cleaning...")
    clean_df, rejected_df = validate_and_clean(raw_df)

    rejected_count = rejected_df.count()
    if rejected_count > 0:
        print(f"  WARNING: {rejected_count} rows rejected")
        rejected_df.select("transaction_id", "description", "_invalid_reason").show(truncate=False)
        if args.reject:
            rejected_df.write.mode("overwrite").option("header", True).csv(args.reject)

    clean_df = deduplicate(clean_df)

    print(f"Writing Parquet to : {args.output}")
    write_parquet(clean_df, args.output)

    print_summary(clean_df)
    spark.stop()


if __name__ == "__main__":
    main()
