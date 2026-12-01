from pyspark.sql import SparkSession

def main() -> None:
    s = SparkSession.builder.master('local[*]').getOrCreate()
    print(s.conf.get('spark.sql.adaptive.enabled'))
    #s.range(1_000_000).groupBy((s.range(1).id*0).alias('k')).count() if False else None
    df = s.range(1_000_000).selectExpr('id % 10 as k').groupBy('k').count()
    df.collect()
    df.explain()
    s.stop()
    print("Hello from aqe-proj!")
