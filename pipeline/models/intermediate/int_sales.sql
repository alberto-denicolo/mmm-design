-- Weekly revenue per dataset and geo, with population where the data have it.
select 'pymc_marketing' as dataset, geo, week, revenue, cast(null as double) as population
from {{ ref('stg_pymc_marketing') }}
union all
select 'robyn', geo, week, revenue, null from {{ ref('stg_robyn') }}
union all
select 'meridian_national', geo, week, revenue, null from {{ ref('stg_meridian_national') }}
union all
select 'meridian_geo', geo, week, revenue, population from {{ ref('stg_meridian_geo') }}
