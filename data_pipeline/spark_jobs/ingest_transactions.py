"""
Ingest raw transaction CSV/Parquet files into the feature store.
Reads from /data/raw, validates schema, and writes to /data/processed.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, trim, upper
from schemas import RAW_TRANSACTION_SCHEMA


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("FinMind-IngestTransactions")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .getOrCreate()
    )


def ingest(spark: SparkSession, input_path: str, output_path: str) -> None:
    df = spark.read.schema(RAW_TRANSACTION_SCHEMA).option("header", True).csv(input_path)

    df_clean = (
        df
        .withColumn("transaction_date", to_timestamp(col("transaction_date"), "yyyy-MM-dd HH:mm:ss"))
        .withColumn("category", upper(trim(col("category"))))
        .withColumn("merchant", trim(col("merchant")))
        .dropDuplicates(["transaction_id"])
        .filter(col("amount") > 0)
    )

    df_clean.write.mode("append").parquet(output_path)
    print(f"Ingested {df_clean.count()} records to {output_path}")


if __name__ == "__main__":
    spark = create_spark_session()
    ingest(spark, "/data/raw/transactions/", "/data/processed/transactions/")
    spark.stop()
