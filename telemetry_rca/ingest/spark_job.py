"""Spark Structured Streaming: Kafka topics to one-minute windows in Cassandra.

Runs inside the Spark container (see docker-compose.yml) and needs only PySpark. Windows are
written in update mode: when late points change a window, its row is overwritten under the same
key, so a restarted job or a repeated batch does not leave duplicates.
"""

from __future__ import annotations

import argparse
import json
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F  # noqa: N812

METRICS = ("cpu", "mem", "latency_p99", "error_rate", "throughput")
WINDOW = "60 seconds"
LATE = "2 minutes"


def read(spark: SparkSession, servers: str, topic: str, schema: str, per_batch: int) -> DataFrame:
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", servers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", per_batch)
        .load()
    )
    row = raw.select(F.from_json(F.col("value").cast("string"), schema).alias("r")).select("r.*")
    return row.withColumn("time", F.timestamp_seconds("ts")).withWatermark("time", LATE)


def with_key(frame: DataFrame) -> DataFrame:
    start = F.unix_timestamp(F.col("window.start"))
    return (
        frame.withColumn("ts_start", start)
        .withColumn("day", F.floor(start / 86400).cast("int"))
        .drop("window")
    )


def metric_windows(points: DataFrame) -> DataFrame:
    parts = []
    for metric in METRICS:
        value = F.when(F.col("metric") == metric, F.col("value"))
        parts += [
            F.avg(value).alias(f"{metric}_mean"),
            F.max(value).alias(f"{metric}_max"),
            F.stddev_samp(value).alias(f"{metric}_std"),
        ]
    grouped = with_key(points.groupBy(F.window("time", WINDOW), "entity").agg(*parts))
    names = [f"{m}_{s}" for m in METRICS for s in ("mean", "max", "std")]
    pairs = [item for name in names for item in (F.lit(name), F.col(name))]
    features = F.map_filter(F.create_map(*pairs), lambda _, value: value.isNotNull())
    return grouped.select("entity", "day", "ts_start", features.alias("features"))


def log_windows(events: DataFrame) -> DataFrame:
    keys = [F.window("time", WINDOW), "entity", "template_id", "level", "message"]
    counted = events.groupBy(*keys).agg(F.count("*").cast("int").alias("count"))
    return with_key(counted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kafka", default="kafka:29092")
    ap.add_argument("--checkpoints", default="/tmp/checkpoints")
    ap.add_argument("--per-batch", type=int, default=1_000_000)
    ap.add_argument("--out", default="/results/spark.json")
    args = ap.parse_args()
    spark = SparkSession.builder.appName("telemetry-windows").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    metric_schema = "entity string, metric string, ts long, value double"
    log_schema = "entity string, ts long, template_id int, level string, message string"
    metrics = read(spark, args.kafka, "telemetry.metrics", metric_schema, args.per_batch)
    logs = read(spark, args.kafka, "telemetry.logs", log_schema, args.per_batch)
    outputs = {
        "windows_by_entity": metric_windows(metrics),
        "logs_by_entity": log_windows(logs),
    }
    report = {}
    # One after the other, so that each rate is measured alone.
    for table, frame in outputs.items():

        def write(batch: DataFrame, _batch_id: int, table: str = table) -> None:
            target = batch.write.format("org.apache.spark.sql.cassandra").mode("append")
            target.options(table=table, keyspace="telemetry").save()

        started = time.perf_counter()
        query = (
            frame.writeStream.outputMode("update")
            .foreachBatch(write)
            .option("checkpointLocation", f"{args.checkpoints}/{table}")
            .trigger(availableNow=True)
            .start()
        )
        query.awaitTermination()
        seconds = time.perf_counter() - started
        progress = [p for p in query.recentProgress if p["numInputRows"]]
        rows = sum(p["numInputRows"] for p in progress)
        report[table] = {
            "input_rows": rows,
            "batches": len(progress),
            "seconds": seconds,
            "rows_per_second": rows / seconds,
            "late_rows_dropped": sum(
                s["numRowsDroppedByWatermark"] for p in progress for s in p["stateOperators"]
            ),
        }
    with open(args.out, "w") as out:
        json.dump(report, out, indent=1)
    print(json.dumps(report))
    spark.stop()


if __name__ == "__main__":
    main()
