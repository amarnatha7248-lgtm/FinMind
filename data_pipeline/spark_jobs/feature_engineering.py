"""
Transforms processed transactions into ML-ready features.
Produces a user-level feature table: spending velocity, category ratios,
day-of-week patterns, rolling averages.
"""

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, avg, sum as _sum, count, dayofweek,
    lag, datediff, when, round as _round
)


def create_spark_session() -> SparkSession:
    return SparkSession.builder.appName("FinMind-FeatureEngineering").getOrCreate()


def build_features(spark: SparkSession, input_path: str, output_path: str) -> None:
    df = spark.read.parquet(input_path)

    user_window = Window.partitionBy("user_id").orderBy("transaction_date")
    rolling_30d = Window.partitionBy("user_id").orderBy("transaction_date").rowsBetween(-30, 0)

    df_features = (
        df
        .withColumn("rolling_avg_30d", _round(avg("amount").over(rolling_30d), 2))
        .withColumn("days_since_last_txn",
                    datediff(col("transaction_date"), lag("transaction_date", 1).over(user_window)))
        .withColumn("day_of_week", dayofweek(col("transaction_date")))
        .withColumn("is_weekend", when(col("day_of_week").isin(1, 7), 1).otherwise(0))
    )

    category_pivot = (
        df
        .groupBy("user_id", "category")
        .agg(_sum("amount").alias("category_total"))
        .groupBy("user_id")
        .pivot("category")
        .sum("category_total")
        .fillna(0)
    )

    df_final = df_features.join(category_pivot, on="user_id", how="left")
    df_final.write.mode("overwrite").parquet(output_path)
    print(f"Feature table written to {output_path}")


if __name__ == "__main__":
    spark = create_spark_session()
    build_features(spark, "/data/processed/transactions/", "/data/features/user_features/")
    spark.stop()
