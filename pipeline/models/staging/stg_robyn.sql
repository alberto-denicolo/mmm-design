-- Robyn simulated weekly data: five paid channels with spend columns; the
-- impression and click columns of Facebook and search are not used.
select
    cast("DATE" as date) as week,
    'national' as geo,
    cast(revenue as double) as revenue,
    cast(tv_S as double) as spend_tv,
    cast(ooh_S as double) as spend_ooh,
    cast(print_S as double) as spend_print,
    cast(facebook_S as double) as spend_facebook,
    cast(search_S as double) as spend_search,
    cast(competitor_sales_B as double) as control_competitor_sales,
    cast(newsletter as double) as control_newsletter,
    case when events = 'event1' then 1.0 else 0.0 end as control_event_1,
    case when events = 'event2' then 1.0 else 0.0 end as control_event_2
from {{ source('raw', 'robyn') }}
