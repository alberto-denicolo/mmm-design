-- Regions of the geo dataset: size, mean spend per channel and revenue, the
-- inputs of the geo design.
select
    s.dataset,
    s.geo,
    any_value(r.population) as population,
    avg(r.revenue) as mean_weekly_revenue,
    s.channel,
    avg(s.spend) as mean_spend
from {{ ref('int_spend') }} as s
inner join {{ ref('int_sales') }} as r
    on s.dataset = r.dataset and s.geo = r.geo and s.week = r.week
where s.dataset = 'meridian_geo'
group by s.dataset, s.geo, s.channel
order by s.geo, s.channel
