FROM apache/spark:3.5.7-java17-python3

USER root
# Fetch the Kafka source and the Cassandra sink at build time, not at every start.
ENV PACKAGES=org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.7,com.datastax.spark:spark-cassandra-connector_2.12:3.5.1
RUN printf 'print("ready")\n' > /tmp/noop.py \
    && /opt/spark/bin/spark-submit --packages $PACKAGES --conf spark.jars.ivy=/opt/ivy /tmp/noop.py

CMD ["sh", "-c", "exec /opt/spark/bin/spark-submit --master 'local[4]' --driver-memory 2g \
  --packages $PACKAGES --conf spark.jars.ivy=/opt/ivy \
  --conf spark.sql.shuffle.partitions=8 --conf spark.sql.session.timeZone=UTC \
  --conf spark.cassandra.connection.host=cassandra /job/spark_job.py"]
