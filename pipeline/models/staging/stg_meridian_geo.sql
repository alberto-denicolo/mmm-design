-- Meridian geo example: 20 regions with their population.
select
    cast(time as date) as week,
    lower(geo) as geo,
    cast(population as double) as population,
    cast(conversions as double) * cast(revenue_per_conversion as double) as revenue,
    cast(Channel0_spend as double) as spend_channel_0,
    cast(Channel1_spend as double) as spend_channel_1,
    cast(Channel2_spend as double) as spend_channel_2,
    cast(Channel3_spend as double) as spend_channel_3,
    cast(competitor_activity_score_control as double) as control_competitor_activity,
    cast(sentiment_score_control as double) as control_sentiment
from {{ source('raw', 'meridian_geo') }}
