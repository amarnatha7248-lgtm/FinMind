"""
Unit tests for the PySpark data pipeline.
Uses a local SparkSession so no cluster is needed.
"""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder
        .master("local[1]")
        .appName("finmind-test")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


SAMPLE_SCHEMA = StructType([
    StructField("transaction_id",   StringType(), False),
    StructField("user_id",          StringType(), False),
    StructField("transaction_date", StringType(), False),
    StructField("amount",           DoubleType(), False),
    StructField("category",         StringType(), True),
    StructField("merchant",         StringType(), True),
])

SAMPLE_DATA = [
    ("txn_001", "user_1", "2025-01-15 10:30:00", 1200.0, "food", "Zomato"),
    ("txn_002", "user_1", "2025-01-16 14:00:00", 500.0,  "transport", "Ola"),
    ("txn_001", "user_1", "2025-01-15 10:30:00", 1200.0, "food", "Zomato"),  # duplicate
    ("txn_003", "user_2", "2025-01-17 09:00:00", -50.0,  "refund", "Amazon"), # negative
]


def test_dedup_and_negative_filter(spark):
    df = spark.createDataFrame(SAMPLE_DATA, schema=SAMPLE_SCHEMA)
    from pyspark.sql.functions import upper, trim, col

    df_clean = (
        df
        .dropDuplicates(["transaction_id"])
        .filter(col("amount") > 0)
        .withColumn("category", upper(trim(col("category"))))
    )

    assert df_clean.count() == 2
    categories = {r.category for r in df_clean.collect()}
    assert "FOOD" in categories
    assert "TRANSPORT" in categories


def test_category_upper_trim(spark):
    df = spark.createDataFrame(
        [("txn_010", "user_3", "2025-01-18 12:00:00", 300.0, "  Entertainment  ", "Netflix")],
        schema=SAMPLE_SCHEMA,
    )
    from pyspark.sql.functions import upper, trim, col

    df_clean = df.withColumn("category", upper(trim(col("category"))))
    assert df_clean.first().category == "ENTERTAINMENT"
