from pyspark.sql import functions as F

df = spark.range(10).withColumn(
    "message",
    F.lit("Olist Lakehouse deployment is working")
)

display(df)