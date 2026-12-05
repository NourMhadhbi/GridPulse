import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import coalesce, col, from_json, lit, to_date
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    LongType,
    MapType,
    StringType,
    StructField,
    StructType,
)


EVENT_SCHEMA = StructType(
    [
        StructField("replay_id", StringType(), True),
        StructField("household_id", StringType(), True),
        StructField("day", StringType(), True),
        StructField("consumption_kwh", DoubleType(), True),
        StructField("reading_count", LongType(), True),
        StructField("usable", BooleanType(), True),
        StructField("features_json", StringType(), True),
    ]
)


def main() -> None:
    bootstrap_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    topic = os.environ.get("KAFKA_TOPIC", "gridpulse.daily.readings")
    output = os.environ.get(
        "STREAM_OUTPUT", "/data/processed/realtime_stream"
    )
    rejected_output = os.environ.get(
        "STREAM_REJECTED_OUTPUT", "/data/processed/rejected_stream"
    )
    checkpoint = os.environ.get(
        "STREAM_CHECKPOINT", "/data/processed/checkpoints/daily_stream"
    )
    spark = SparkSession.builder.appName("GridPulseDailyStructuredStreaming").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.shuffle.partitions", "4")

    kafka_events = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", "20")
        .load()
    )
    decoded = (
        kafka_events.select(
            from_json(col("value").cast("string"), EVENT_SCHEMA).alias("event")
        )
        .select("event.*")
        .withColumn("day", to_date(col("day")))
    )
    quality_pass = (
        col("replay_id").isNotNull()
        & col("household_id").rlike("^MAC[0-9]{6}$")
        & col("day").isNotNull()
        & col("consumption_kwh").isNotNull()
        & (col("consumption_kwh") >= 0)
        & col("reading_count").isNotNull()
        & (col("reading_count") >= 0)
        & (col("reading_count") <= 48)
        & (col("usable") == True)
        & from_json(
            col("features_json"), MapType(StringType(), DoubleType())
        ).isNotNull()
    )
    def write_batch(batch, batch_id: int) -> None:
        valid_batch = batch.filter(quality_pass).dropDuplicates(
            ["replay_id", "household_id", "day"]
        )
        rejected_batch = batch.filter(~coalesce(quality_pass, lit(False)))
        valid_count = valid_batch.count()
        rejected_count = rejected_batch.count()
        if valid_count:
            (
                valid_batch.write.mode("overwrite")
                .parquet(f"{output}/batch_id={batch_id}")
            )
        if rejected_count:
            (
                rejected_batch.write.mode("overwrite")
                .json(f"{rejected_output}/batch_id={batch_id}")
            )
        print(
            f"Micro-lot {batch_id} terminé : "
            f"{valid_count} valides, {rejected_count} rejetés.",
            flush=True,
        )

    query = (
        decoded.writeStream.outputMode("append")
        .option("checkpointLocation", checkpoint)
        .foreachBatch(write_batch)
        .start()
    )
    try:
        query.awaitTermination()
    finally:
        for query in spark.streams.active:
            query.stop()
        spark.stop()


if __name__ == "__main__":
    main()
