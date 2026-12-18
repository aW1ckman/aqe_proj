import gc
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as sf

from pathlib import Path

FIXED_VARS = {
    "event_dir": f"{Path(__file__).resolve().parents[2]}/tmp/spark_event",
    "temp_spark_dir": f"{Path(__file__).resolve().parents[2]}/tmp/spark_tmp"
}


def build_spark(conf_builder=None):
    event_dir = FIXED_VARS["event_dir"]
    tmp_dir = FIXED_VARS["temp_spark_dir"]
    
    builder = (
        SparkSession.builder.master('local[16]')
        .appName("aqe-map")
        .config("spark.driver.memory", "8g")
        .config("spark.ui.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.eventLog.enabled", "true")

    )
    # Where shuffle and event files go
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(event_dir, exist_ok=True)
    builder = builder.config("spark.local.dir", tmp_dir)
    builder = builder.config("spark.eventLog.dir", f"file://{event_dir}")
    builder = builder.config("spark.history.fs.logDirectory", f"file://{event_dir}")
    if conf_builder:
        builder.config(map=conf_builder())
    return builder.getOrCreate()


def conf_builder():
    """
    property names: useful

    Coalsecing post shuffle partitions - enabled by default
    spark.sql.adaptive.coalescePartitions.minPartitionSize (default: 1mb)
    spark.sql.adaptive.coalescePartitions.initialPartitionNum (default: equals spark.sql.shuffle.partitions)
    spark.sql.adaptive.advisoryPartitionSizeInBytes (default: 64mb)

    Splitting skewed shuffle partitions - enabled by default
    spark.sql.adaptive.rebalancePartitionsSmallPartitionFactor (defailt: 0.2)

    Converting sort-merge join to broadcast join - enabled by default
    spark.sql.adaptive.autoBroadcastJoinThreshold (default: equals spark.sql.autoBroadcastJoinThreshold)

    Converting sort-merge join to shuffled hash join - partially enabled by default
    - spark.sql.adaptive.convertSortMergeJoinToShuffledHashJoin.lookThroughOperators.enabled (default: false) - additionally looks through non-shuffle operators
    spark.sql.adaptive.maxShuffledHashJoinLocalMapThreshold (default: 0)
    spark.sql.adaptive.convertSortMergeJoinToShuffledHashJoin.minWideningFactor (default: 1.0)
    spark.sql.adaptive.costEvaluator.countLocalSort.enabled (defauly: equals spark.sql.adaptive.convertSortMergeJoinToShuffledHashJoin.lookThroughOperators.enabled)

    Optimizing skew join
    spark.sql.adaptive.skewJoin.skewedPartitionFactor (default: 5.0)
    spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes (default: 256mb)
    spark.sql.adaptive.forceOptimizeSkewedJoin (default: false)

    Advanced optimisations
    spark.sql.adaptive.optimizer.excludedRules (default: none)
    spark.sql.adaptive.customCostEvaluatorClass (default: SimpleCostEvaluator)
    """

    c = {
        "spark.sql.adaptive.coalescePartitions.parallelismFirst": "false",
        "spark.sql.shuffle.partitions": "200",
        "spark.sql.autoBroadcastJoinThreshold": -1, # remove static threshold
    }
    return c


def log_to_bytes(n):
    return str(round(2 ** float(n)))

def release_shuffle_files(s):
    gc.collect()
    s.sparkContext._jvm.System.gc()
    time.sleep(1)  # the cleaner runs asynchronously

def main() -> None:
    s = build_spark(conf_builder)
    
    # df = s.range(20_000_000).selectExpr('id % 10 as k').groupBy('k').count()
    # df2 = s.range(2_000_000).selectExpr('id % 20 as f').groupBy('f').count()
    data_dir = os.path.expanduser("~/aqe_data")
    
    fact = s.read.parquet(os.path.join(data_dir, "fact"))
    dim = s.read.parquet(os.path.join(data_dir, "dim"))

    print(f"{fact.schema}, {dim.schema}")
    # fact.show()
    # dim.show()
    # shody warmup
    # fact.join(dim, "key").groupBy("category").agg(sf.sum("value"), sf.count("*").alias("count"), sf.max(sf.length("dpad"))).collect()
    
    def final_plan(plans):
        for plan in plans:
            pass
    
    for n in range(18, 19):
        release_shuffle_files(s)
        s.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", log_to_bytes(n))
        t0 = time.perf_counter()
        q = (
            fact.join(dim, "key").groupBy("category")
            .agg(sf.sum("value"), sf.count("*").alias("n"), sf.max(sf.length("pad")))
        )
        rows = q.collect()
        print(len(rows))
        secs = time.perf_counter() - t0
        
        # Extract plan
        plan = q._jdf.queryExecution().executedPlan().executedPlan().plan()# pyright: ignore[reportOptionalCall]
        print(plan.getClass().getName())
        def traverse(plan, end_plans):
            print(plan.nodeName())
            if plan.nodeName() == "ShuffleQueryStage":
                end_plans.append(plan)
                return end_plans
            if plan.children().isEmpty():
                return end_plans
            it = plan.children().iterator()
            while it.hasNext():
                traverse(it.next(), end_plans)
            return end_plans
            
        p_i1 = traverse(plan, [])
        print("-----")
        if p_i1:
            l = p_i1[0]
            p_i2 = traverse(l.plan(), [])
            fact = p_i2[0].getRuntimeStatistics().sizeInBytes()
            dim = p_i2[1].getRuntimeStatistics().sizeInBytes()
            print(f"fact: {fact} dim: {dim}")
        else:
            print("No ShuffleQueryStage found")
        
        #p = plan.children().apply(0).children().apply(0).children().apply(0).children().apply(0)
        #p2 = p.plan().children().apply(0).children().apply(0).children().apply(0).children().apply(0)
        # print(p.getRuntimeStatistics().simpleString())
        # it = p2.children().iterator()
        # while it.hasNext():
        #     print("-_-_-_--_-_-_--_-_-_--_-_-_-")
        #     print(it.next())
        #     print("-_-_-_--_-_-_--_-_-_--_-_-_-")
        # print("-------------")
        # print(p2.nodeName())
        
        # plan = q._jdf.queryExecution().executedPlan().toString() # pyright: ignore[reportOptionalCall]
        # p = plan.split("== Initial Plan ==")
        # final = p[0]
        # initial = p[1]
        # stats = {
        #     "coalesced": "coalesced" in final,
        #     "skew_split": "skew" in final.lower(),
        #     "broadcast_join": "BroadcastHashJoin" in final,
        #     "sort_merge_join": "SortMergeJoin" in final,
        #     "shuffled_hash_join": "ShuffledHashJoin" in final,
        #     "init_broadcast_join": "BroadcastHashJoin" in initial,
        #     "init_sort_merge_join": "SortMergeJoin" in initial,
        #     "init_shuffled_hash_join": "ShuffledHashJoin" in initial,
        # }
        
        # print(f"Broadcast: {s.conf.get('spark.sql.adaptive.autoBroadcastJoinThreshold')}, runtime_s: {secs}, ")
        # print(stats)
    s.stop()
    # print(s.conf.get('spark.sql.adaptive.autoBroadcastJoinThreshold'))
    


if __name__ == "__main__":
    main()

