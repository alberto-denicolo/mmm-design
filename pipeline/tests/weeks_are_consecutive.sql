-- Weekly data without gaps: consecutive weeks are seven days apart.
select dataset, geo, week, prev_week
from (
    select
        dataset,
        geo,
        week,
        lag(week) over (partition by dataset, geo order by week) as prev_week
    from {{ ref('int_sales') }}
)
where prev_week is not null and date_diff('day', prev_week, week) <> 7
