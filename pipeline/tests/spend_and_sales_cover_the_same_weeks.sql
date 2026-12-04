-- Every week with spend has revenue, and the other way round.
select dataset, geo, week
from {{ ref('int_spend') }}
except
select dataset, geo, week
from {{ ref('int_sales') }}
union all
select dataset, geo, week
from {{ ref('int_sales') }}
except
select dataset, geo, week
from {{ ref('int_spend') }}
