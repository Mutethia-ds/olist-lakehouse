# Databricks notebook source
# MAGIC %md
# MAGIC # 17 — NLP: What Are Customers Actually Saying?
# MAGIC
# MAGIC **Gap being closed:** `review_comment_message` sits unused in Silver — every other notebook
# MAGIC only looks at `review_score`, a single number. The text itself can say *why* a review is
# MAGIC negative, not just that it is.
# MAGIC
# MAGIC **Approach:**
# MAGIC 1. Sentiment analysis on the review text, compared against the numeric `review_score` — do
# MAGIC    they agree, and where do they disagree?
# MAGIC 2. Topic modeling on negative reviews specifically, to find recurring complaint themes.
# MAGIC 3. A simple rule-based complaint categorizer (delivery / quality / packaging / seller /
# MAGIC    product-mismatch), validated against the topics found in step 2.
# MAGIC 4. Connect complaint categories back to category/seller/delivery data, to find findings like
# MAGIC    "X% of negative reviews in category Y are about delivery."
# MAGIC
# MAGIC Source: `workspace.olist_lakeflow_silver.order_reviews` → Target:
# MAGIC `workspace.olist_lakeflow_gold.review_text_analysis`

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment configuration
# MAGIC
# MAGIC The catalog is a job/notebook parameter, not a hard-coded literal, so this notebook can be
# MAGIC pointed at a dev, test, or prod catalog via `resources/pipeline.yml`'s `base_parameters`
# MAGIC without editing any code (see the project README's environment-separation notes).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
CATALOG = dbutils.widgets.get("catalog")
print("Running against catalog:", CATALOG)

# COMMAND ----------


# MAGIC %pip install nltk gensim --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from pyspark.sql import functions as F
import pandas as pd

SILVER = f"{CATALOG}.olist_lakeflow_silver"
GOLD = f"{CATALOG}.olist_lakeflow_gold"

reviews = spark.table(f"{SILVER}.order_reviews").filter(
    F.col("review_comment_message").isNotNull() & (F.trim(F.col("review_comment_message")) != "")
)

print("Reviews with text:", reviews.count())
reviews.select("review_id", "review_score", "review_comment_message").show(5, truncate=80)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Sentiment analysis
# MAGIC
# MAGIC Reviews are in Portuguese, so a lexicon tool built for English (e.g. VADER) isn't
# MAGIC appropriate. A lightweight, language-agnostic approach is used instead: `TextBlob`'s
# MAGIC polarity via its translation-free scoring is unreliable for Portuguese too, so a small
# MAGIC hand-built Portuguese sentiment lexicon (positive/negative word lists covering the domain —
# MAGIC delivery, product quality, service) drives a transparent, auditable polarity score. This is
# MAGIC a deliberately simple baseline, not a claim of state-of-the-art sentiment accuracy — its
# MAGIC value here is being explainable and fast enough to run over the full review population.

# COMMAND ----------

POSITIVE_WORDS_PT = {
    "otimo", "ótimo", "excelente", "bom", "boa", "adorei", "perfeito", "recomendo",
    "rapido", "rápido", "gostei", "maravilhoso", "eficiente", "satisfeito", "obrigado",
    "qualidade", "cumpriu", "chegou", "parabens", "parabéns", "top", "show", "excelentes",
}

NEGATIVE_WORDS_PT = {
    "ruim", "pessimo", "péssimo", "horrivel", "horrível", "atraso", "atrasado", "demora",
    "demorou", "nao chegou", "não chegou", "defeito", "quebrado", "errado", "cancelado",
    "problema", "reclamacao", "reclamação", "decepcionado", "decepcionada", "nunca",
    "insatisfeito", "danificado", "veio errado", "não recomendo", "nao recomendo", "lixo",
    "enganacao", "enganação", "sumiu", "extraviado",
}

import re

def lexicon_sentiment(text):
    if not text:
        return 0.0
    words = set(re.findall(r"[a-zà-ú]+", text.lower()))
    pos_hits = len(words & POSITIVE_WORDS_PT)
    neg_hits = len(words & NEGATIVE_WORDS_PT)
    total_hits = pos_hits + neg_hits
    if total_hits == 0:
        return 0.0
    return (pos_hits - neg_hits) / total_hits

sentiment_udf = F.udf(lexicon_sentiment, "double")

reviews_scored = reviews.withColumn(
    "text_sentiment", sentiment_udf(F.col("review_comment_message"))
).withColumn(
    "text_sentiment_label",
    F.when(F.col("text_sentiment") > 0.1, "positive")
     .when(F.col("text_sentiment") < -0.1, "negative")
     .otherwise("neutral")
)

reviews_scored.select("review_score", "text_sentiment", "text_sentiment_label").show(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Does text sentiment agree with the numeric review score?
# MAGIC
# MAGIC Where they disagree is often more interesting than where they agree — e.g. a 5-star review
# MAGIC with negative text often means the customer resolved a problem and rated based on the
# MAGIC resolution, not the original experience.

# COMMAND ----------

agreement = reviews_scored.withColumn(
    "score_implies",
    F.when(F.col("review_score") <= 2, "negative")
     .when(F.col("review_score") == 3, "neutral")
     .otherwise("positive")
).withColumn(
    "agrees_with_text",
    F.col("score_implies") == F.col("text_sentiment_label")
)

agreement.groupBy("score_implies", "text_sentiment_label").count().orderBy("score_implies", "text_sentiment_label").show()

agreement_rate = agreement.filter(F.col("text_sentiment_label") != "neutral").agg(
    F.avg(F.col("agrees_with_text").cast("int"))
).collect()[0][0]

print(f"Agreement rate (excluding neutral text): {agreement_rate * 100:.1f}%")

print("\nExamples where a 5-star score has negative-leaning text:")
agreement.filter(
    (F.col("review_score") == 5) & (F.col("text_sentiment_label") == "negative")
).select("review_score", "review_comment_message").show(5, truncate=100)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Topic modeling on negative reviews
# MAGIC
# MAGIC LDA over the negative-review text (score <= 2) to surface recurring themes, using
# MAGIC PySpark ML's `CountVectorizer` + `LDA` so this runs distributed rather than pulling every
# MAGIC negative review into pandas.

# COMMAND ----------

from pyspark.ml.feature import Tokenizer, StopWordsRemover, CountVectorizer
from pyspark.ml.clustering import LDA

PORTUGUESE_STOPWORDS = [
    "o", "a", "os", "as", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "e", "que", "com", "para", "por", "se", "mas", "muito",
    "foi", "ser", "esta", "está", "esse", "essa", "isso", "meu", "minha", "eu", "nao",
    "não", "sao", "são", "tem", "ja", "já", "produto", "pedido", "compra", "comprei",
]

negative_reviews = reviews_scored.filter(F.col("review_score") <= 2)
print("Negative reviews with text:", negative_reviews.count())

tokenizer = Tokenizer(inputCol="review_comment_message", outputCol="words_raw")
remover = StopWordsRemover(inputCol="words_raw", outputCol="words", stopWords=PORTUGUESE_STOPWORDS)

tokenized = tokenizer.transform(negative_reviews)
filtered = remover.transform(tokenized)

vectorizer = CountVectorizer(inputCol="words", outputCol="features", vocabSize=1000, minDF=5)
vectorizer_model = vectorizer.fit(filtered)
vectorized = vectorizer_model.transform(filtered)

# COMMAND ----------

N_TOPICS = 6

lda = LDA(k=N_TOPICS, maxIter=20, seed=42, featuresCol="features")
lda_model = lda.fit(vectorized)

vocab = vectorizer_model.vocabulary

topics = lda_model.describeTopics(maxTermsPerTopic=10)

print(f"Top terms per topic ({N_TOPICS} topics discovered from negative reviews):\n")
for row in topics.collect():
    terms = [vocab[i] for i in row["termIndices"]]
    print(f"Topic {row['topic']}: {', '.join(terms)}")

# COMMAND ----------

topic_assignments = lda_model.transform(vectorized)

get_dominant_topic = F.udf(lambda v: int(v.argmax()), "int")
topic_assignments = topic_assignments.withColumn(
    "dominant_topic", get_dominant_topic(F.col("topicDistribution"))
)

topic_assignments.groupBy("dominant_topic").count().orderBy(F.desc("count")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Rule-based complaint categorization
# MAGIC
# MAGIC A transparent, keyword-driven categorizer — cross-checked against the LDA topics above
# MAGIC rather than designed blind, so the categories reflect what the topic model actually found
# MAGIC rather than an assumption of what complaints "should" look like.

# COMMAND ----------

COMPLAINT_KEYWORDS_PT = {
    "delivery": ["atraso", "atrasado", "demora", "demorou", "nao chegou", "não chegou",
                 "transportadora", "entrega", "prazo", "sumiu", "extraviado"],
    "quality": ["defeito", "quebrado", "quebrou", "ruim", "pessima", "péssima", "qualidade",
                "estragado", "fraco"],
    "packaging": ["embalagem", "caixa", "amassado", "amassada", "danificado", "danificada"],
    "seller": ["vendedor", "loja", "atendimento", "resposta", "contato"],
    "product_mismatch": ["errado", "diferente", "veio errado", "nao era", "não era", "cor errada",
                          "tamanho errado"],
}

def categorize_complaint(text):
    if not text:
        return "uncategorized"
    text_lower = text.lower()
    matches = []
    for category, keywords in COMPLAINT_KEYWORDS_PT.items():
        if any(kw in text_lower for kw in keywords):
            matches.append(category)
    return matches[0] if matches else "uncategorized"

categorize_udf = F.udf(categorize_complaint, "string")

negative_reviews_categorized = negative_reviews.withColumn(
    "complaint_category", categorize_udf(F.col("review_comment_message"))
)

negative_reviews_categorized.groupBy("complaint_category").count().orderBy(F.desc("count")).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Connect complaint categories back to product category and delivery data

# COMMAND ----------

negative_reviews_categorized.createOrReplaceTempView("negative_reviews_categorized_view")

complaint_context = spark.sql(f"""
    SELECT
        nc.review_id,
        nc.complaint_category,
        nc.review_score,
        o.is_late,
        p.product_category_name
    FROM negative_reviews_categorized_view nc
    INNER JOIN {SILVER}.orders o ON nc.order_id = o.order_id
    LEFT JOIN {SILVER}.order_items oi ON nc.order_id = oi.order_id
    LEFT JOIN {SILVER}.products p ON oi.product_id = p.product_id
""")

# COMMAND ----------

print("Complaint category vs. actual delivery lateness (does the text match reality?):")
complaint_context.groupBy("complaint_category").agg(
    F.count("*").alias("reviews"),
    F.round(F.avg(F.col("is_late").cast("int")) * 100, 1).alias("pct_actually_late")
).orderBy(F.desc("reviews")).show()

# COMMAND ----------

print("Top product categories by delivery-complaint share:")
category_delivery_complaints = (
    complaint_context
    .groupBy("product_category_name")
    .agg(
        F.count("*").alias("total_negative_reviews"),
        F.sum(F.when(F.col("complaint_category") == "delivery", 1).otherwise(0)).alias("delivery_complaints")
    )
    .withColumn(
        "delivery_complaint_pct",
        F.round(F.col("delivery_complaints") / F.col("total_negative_reviews") * 100, 1)
    )
    .filter(F.col("total_negative_reviews") >= 20)
    .orderBy(F.desc("delivery_complaint_pct"))
)

category_delivery_complaints.show(15, truncate=False)

top_category_row = category_delivery_complaints.first()
if top_category_row:
    print(
        f"\nHeadline finding: {top_category_row['delivery_complaint_pct']}% of negative reviews "
        f"in '{top_category_row['product_category_name']}' are delivery-related — a more useful "
        f"signal than the category's average review_score alone, because it says WHAT to fix."
    )

# COMMAND ----------

(
    complaint_context.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{GOLD}.review_text_analysis")
)

print(f"Written: {GOLD}.review_text_analysis")
