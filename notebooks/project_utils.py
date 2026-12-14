"""
Small helpers shared by all notebooks.

It contains only three things:
1. Paths of the data folders.
2. get_spark: start Spark with settings that work on Windows.
3. save_parquet: save a Spark DataFrame as a Parquet file.
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------
# 1. Paths (computed from the location of this file)
# ---------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"


# ---------------------------------------------
# 2. Start Spark
# ---------------------------------------------
def get_spark(app_name="KuaiRand_Recommendation"):
    # Make Spark use the same Python as the notebook
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    # Spark rejects computer names that contain "_", so we use localhost
    os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")                       # use all CPU cores
        .config("spark.driver.memory", "4g")
        .config("spark.driver.host", "localhost")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ---------------------------------------------
# 3. Save as Parquet
# ---------------------------------------------
def save_parquet(df, name):
    """
    Save a Spark DataFrame to data/processed/<name>.parquet

    Why not df.write.parquet?
    On Windows, Spark needs an extra program (winutils.exe) to write files.
    Instead we convert the table to pandas and save it with pyarrow.
    This is fine for the size of KuaiRand-Pure, and Spark reads the file normally afterwards.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.toPandas().to_parquet(path, index=False)
    return path
