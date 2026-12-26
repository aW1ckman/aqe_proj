import csv
import gc
import os
import random
import time
from datetime import datetime
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as sf

FIXED_VARS = {
    "event_dir": f"{Path(__file__).resolve().parents[2]}/tmp/spark_event",
    "temp_spark_dir": f"{Path(__file__).resolve().parents[2]}/tmp/spark_tmp"
}

# CSV row: run id, order, repeat, warm-up flag, thresholds set (int bytes), wall time, initial + final join type, AQEShuffleRead labels (coalesced / skewed / local), plan hash. Full plan text goes to its own file.
FIXED_FIELDS = ["app_id", "query_id", "order", "repeats", "warm_up", "broadcast_t", "wall_time", "invalid", "runtime_s"]
LOG_PATH = "broadcast_t.csv"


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


def run_job(fact, dim) -> tuple[dict, dict]:
    
    q = (
        fact.join(dim, "key").groupBy("category")
        .agg(sf.sum("value"), sf.count("*").alias("n"), sf.max(sf.length("pad")))
    )
    t0 = time.perf_counter()
    rows = q.collect()
    secs = time.perf_counter() - t0
    print(len(rows))
    
    stats = extract_plan_stats(q)
    info = {}
    info["query_id"] =  q._jdf.queryExecution().queryId().toString()
    info["runtime_s"] = round(secs, 3)
    
    return stats, info

def extract_plan_stats(q):
    t_star = extract_tstar(q._jdf.queryExecution().executedPlan().executedPlan().plan())
    stats: dict[str, bool | int | None] = extract_plan(q._jdf.queryExecution().executedPlan().toString())
    stats["smallest_join_input_b"] = t_star

    return stats

def extract_tstar(plan):
    def traverse(plan, end_plans):
        if plan.nodeName().endswith("QueryStage"):
            if plan.nodeName() == "BroadcastQueryStage":
                traverse(plan.plan(), end_plans)
                return end_plans
            end_plans.append(plan)
            return end_plans
        if plan.children().isEmpty():
            return end_plans
        it = plan.children().iterator()
        i = 0
        while it.hasNext():
            i += 1
            traverse(it.next(), end_plans)
        return end_plans
    
    found = False
    fail = False
    branches = [plan]
    t_star = None
    while not found and not fail:
        tmp_branches = []
        for branch in branches:
            tmp_branches.append(traverse(branch, []))
        branches = []
        for branch in tmp_branches:
            if len(branch) == 2:
                found = True
                print(f"{branch[0].getRuntimeStatistics().sizeInBytes()}, {branch[1].getRuntimeStatistics().sizeInBytes()}")
                t_star = min(branch[0].getRuntimeStatistics().sizeInBytes(), branch[1].getRuntimeStatistics().sizeInBytes())
                break
            else:
                for b in branch:
                    if b.getClass().getName().endswith("QueryStageExec"):
                        branches.append(b.plan())
        if not branches and not found:
            fail = True
    if fail:
        print("No join was done")

    return t_star

def extract_plan(plan):
    p = plan.split("== Initial Plan ==")
    final = p[0]
    initial = p[1]
    stats: dict[str, bool | int | None] = {
        "coalesced": "coalesced" in final,
        "skew_split": "skew" in final.lower(),
        "broadcast_join": "BroadcastHashJoin" in final,
        "sort_merge_join": "SortMergeJoin" in final,
        "shuffled_hash_join": "ShuffledHashJoin" in final,
        "init_broadcast_join": "BroadcastHashJoin" in initial,
        "init_sort_merge_join": "SortMergeJoin" in initial,
        "init_shuffled_hash_join": "ShuffledHashJoin" in initial,
    }
    return stats

def generate_csv(stats, *args, **kwargs):
    pass

def setup(fact, dim, s):
    stats, info = run_job(fact, dim)
    fields = FIXED_FIELDS + list(stats.keys())
    stats.update(info)
    
    t_star = stats["smallest_join_input_b"]
    default_stats(stats, s)
    
    with open(LOG_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
    
    write_csv(stats, LOG_PATH, fields)
    
    return fields, t_star

def warmup(fact, dim, s, thresholds, fields):
    for t in thresholds:
        s.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", t)
        stats, info = run_job(fact, dim)
        stats.update(info)
        default_stats(stats, s)
        write_csv(stats, LOG_PATH, fields)
        release_shuffle_files(s)


def default_stats(stats, s):
    stats["app_id"] = s.sparkContext.applicationId
    stats["order"] = 0
    stats["repeats"] = 1
    stats["warm_up"] = True
    stats["broadcast_t"] = s.conf.get('spark.sql.adaptive.autoBroadcastJoinThreshold') # could also use t but this is direct
    stats["wall_time"] = datetime.now().isoformat(timespec="seconds")
    if stats["smallest_join_input_b"] == None:
        stats["invalid"] = True
    else:
        stats["invalid"] = False

def write_csv(stats, log_path, fields):
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writerow(stats)

def main() -> None:
    random.seed(40)
    s = build_spark(conf_builder)
    app_id = s.sparkContext.applicationId
    
    # df = s.range(20_000_000).selectExpr('id % 10 as k').groupBy('k').count()
    # df2 = s.range(2_000_000).selectExpr('id % 20 as f').groupBy('f').count()
    data_dir = os.path.expanduser("~/aqe_data")
    
    fact = s.read.parquet(os.path.join(data_dir, "fact"))
    dim = s.read.parquet(os.path.join(data_dir, "dim"))
    
    
    # Idea: use the warmup as a setup for the fields and finding t* (useful for step 4)
    # With t_star, i can set a few thresholds around the boundary and repeat them
    # Should work for broadcast, will look at the rest later
    fields, t_star = setup(fact, dim, s)
    
    t_u = t_star - 1
    t_o = t_star
    
    runs = [[t_u, t_o] for _ in range(15)]
    for sub in runs:
        random.shuffle(sub)
    print(runs)
    
    warmup(fact, dim, s, [t_u, t_o], fields)
    
    order = 0
    for repeat, thresholds in enumerate(runs):
        for t in thresholds:
            s.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", t)
            stats, info = run_job(fact, dim)
            stats.update(info)
            stats["app_id"] = app_id
            stats["order"] = order+1
            stats["repeats"] = repeat
            stats["warm_up"] = False
            stats["broadcast_t"] = s.conf.get('spark.sql.adaptive.autoBroadcastJoinThreshold') # could also use t but this is direct
            stats["wall_time"] = datetime.now().isoformat(timespec="seconds")
            if stats["smallest_join_input_b"] == None:
                stats["invalid"] = True
            else:
                stats["invalid"] = False
            
            write_csv(stats, LOG_PATH, fields)
            release_shuffle_files(s)
            order += 1
        
        
    s.stop()
    # print(s.conf.get('spark.sql.adaptive.autoBroadcastJoinThreshold'))
    


if __name__ == "__main__":
    main()

