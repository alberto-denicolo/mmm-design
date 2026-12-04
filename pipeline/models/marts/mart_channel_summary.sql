-- Descriptors of each channel's spend history, per dataset and geo: the
-- quantities that sit next to the identifiability index in the paper.
with spend as (
    select
        s.*,
        avg(spend) over (partition by dataset, geo, channel) as mean_spend,
        lag(spend) over (partition by dataset, geo, channel order by week) as prev_spend
    from {{ ref('int_spend') }} as s
),

per_channel as (
    select
        dataset,
        geo,
        channel,
        count(*) as weeks,
        min(week) as first_week,
        max(week) as last_week,
        avg(spend) as mean_spend,
        stddev_pop(spend) / nullif(avg(spend), 0) as cv,
        avg(case when spend = 0 then 1.0 else 0.0 end) as zero_share,
        max(spend) / nullif(avg(spend), 0) as max_over_mean,
        corr(spend, prev_spend) as lag1_autocorr
    from spend
    group by dataset, geo, channel
),

pairs as (
    select
        a.dataset,
        a.geo,
        a.channel,
        max(abs(corr_value)) as max_abs_corr
    from (
        select
            x.dataset,
            x.geo,
            x.channel,
            y.channel as other,
            corr(x.spend, y.spend) as corr_value
        from {{ ref('int_spend') }} as x
        inner join {{ ref('int_spend') }} as y
            on x.dataset = y.dataset
            and x.geo = y.geo
            and x.week = y.week
            and x.channel <> y.channel
        group by x.dataset, x.geo, x.channel, y.channel
    ) as a
    group by a.dataset, a.geo, a.channel
),

totals as (
    select dataset, geo, sum(mean_spend) as total_mean_spend
    from per_channel
    group by dataset, geo
)

select
    p.*,
    p.mean_spend / t.total_mean_spend as spend_share,
    c.max_abs_corr
from per_channel as p
left join pairs as c using (dataset, geo, channel)
left join totals as t using (dataset, geo)
order by p.dataset, p.geo, p.channel
