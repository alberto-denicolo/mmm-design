-- One row per dataset: size, span and where it comes from.
with sales as (
    select
        dataset,
        count(distinct geo) as geos,
        count(distinct week) as weeks,
        min(week) as first_week,
        max(week) as last_week,
        avg(revenue) as mean_weekly_revenue
    from {{ ref('int_sales') }}
    group by dataset
),

channels as (
    select dataset, count(distinct channel) as channels
    from {{ ref('int_spend') }}
    group by dataset
),

controls as (
    select dataset, count(distinct control) as controls
    from {{ ref('int_controls') }}
    group by dataset
)

select
    d.dataset,
    d.label,
    s.geos,
    s.weeks,
    s.first_week,
    s.last_week,
    c.channels,
    coalesce(k.controls, 0) as controls,
    s.mean_weekly_revenue,
    d.licence,
    d.source,
    d.commit
from {{ ref('datasets') }} as d
inner join sales as s using (dataset)
inner join channels as c using (dataset)
left join controls as k using (dataset)
order by d.dataset
