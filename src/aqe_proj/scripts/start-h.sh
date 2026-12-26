export SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=file:///home/alexa/data-processing/aqe_proj/tmp/spark_event/"

cd ~/data-processing/aqe_proj/.venv/lib/python3.12/site-packages/pyspark/
./sbin/start-history-server.sh

