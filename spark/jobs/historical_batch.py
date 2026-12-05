import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date


def main() -> None:
    source = os.environ.get("BATCH_SOURCE", "/data/silver/daily.parquet")
    destination = os.environ.get(
        "BATCH_OUTPUT", "/data/processed/historical_batch"
    )
    spark = SparkSession.builder.appName("GridPulseHistoricalBatch").getOrCreate()
    try:
        daily = spark.read.parquet(source)
        required = {"LCLid", "day", "n", "somme", "utilisable"}
        missing = required.difference(daily.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans Silver : {sorted(missing)}")

        prepared = (
            daily.withColumn("day", to_date(col("day")))
            .filter(
                (col("day") < "2014-01-01")
                & col("LCLid").isNotNull()
                & col("somme").isNotNull()
                & (col("somme") >= 0)
                & col("utilisable")
            )
            .select(
                col("LCLid").alias("household_id"),
                "day",
                col("somme").cast("double").alias("consumption_kwh"),
                col("n").cast("long").alias("reading_count"),
            )
        )
        rows = prepared.count()
        if rows == 0:
            raise ValueError("Aucune ligne batch valide avant le 2014-01-01.")
        (
            prepared.write.mode("overwrite")
            .parquet(destination)
        )
        print(f"Lignes historiques valides écrites : {rows}.")
        print(f"Période batch : avant le 2014-01-01.")
        print(f"Résultat Parquet : {destination}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
