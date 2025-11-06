from datetime import timedelta
from feast import (
    Entity,
    FeatureView,
    Field,
    BigQuerySource
)
from feast.types import Float32, String, Int64

# 1. Define the BigQuery data source
iris_bq_source = BigQuerySource(
    table=f"warm-cycle-351713.iris_feast_store.iris_data_source",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# 2. Define the Entity
iris_entity = Entity(
    name="iris_id",
    description="The ID of an Iris plant",
)

# 3. Define the Feature View
iris_feature_view = FeatureView(
    name="iris_features",
    entities=[iris_entity],
    ttl=timedelta(days=365),
    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
        Field(name="species", dtype=String)
    ],
    source=iris_bq_source,
    online=True,
    description="Features for the Iris dataset",
)
