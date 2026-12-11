import os, time
import pandas as pd

def run_spark(path="data/bank_transactions.csv", out="artifacts"):
    from pyspark.sql import SparkSession, functions as F
    spark=(SparkSession.builder.master("local[*]").appName("BankFraudSparkBenchmark")
           .config("spark.sql.shuffle.partitions","8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    df=spark.read.csv(path,header=True,inferSchema=True)
    results=[]
    def timed(label, frame, cache=False, shuffle_parts=8):
        spark.conf.set("spark.sql.shuffle.partitions", str(shuffle_parts))
        if cache: frame=frame.cache()
        start=time.perf_counter()
        count=frame.count()
        # Trigger a shuffle-heavy aggregation to make the workload measurable.
        frame.groupBy("merchant_category").agg(
            F.avg("transaction_amount").alias("avg_amount"),
            F.count("*").alias("n")).collect()
        elapsed=time.perf_counter()-start
        results.append({"configuration":label,"rows":count,
                        "partitions":frame.rdd.getNumPartitions(),
                        "elapsed_seconds":elapsed,"cached":cache,
                        "shuffle_partitions":shuffle_parts})
        if cache: frame.unpersist()
    timed("baseline_default_partitions",df,shuffle_parts=8)
    timed("repartition_8",df.repartition(8),shuffle_parts=8)
    timed("repartition_4",df.repartition(4),shuffle_parts=4)
    timed("repartition_8_cached",df.repartition(8),cache=True,shuffle_parts=8)
    timed("repartition_8_shuffle_16",df.repartition(8),shuffle_parts=16)
    os.makedirs(out,exist_ok=True)
    pd.DataFrame(results).to_csv(f"{out}/spark_benchmark.csv",index=False)
    spark.stop()
    return results

if __name__=="__main__":
    try: print(run_spark())
    except Exception as e:
        print("Spark benchmark could not run:",repr(e))
        print("Install Java 11/17 and pyspark; see README.")
