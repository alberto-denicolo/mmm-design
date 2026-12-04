-- PyMC-Marketing example: two channels (already scaled), sales y, two event dummies.
select
    cast(date_week as date) as week,
    'national' as geo,
    cast(y as double) as revenue,
    cast(x1 as double) as spend_x1,
    cast(x2 as double) as spend_x2,
    cast(event_1 as double) as control_event_1,
    cast(event_2 as double) as control_event_2
from {{ source('raw', 'pymc_marketing') }}
