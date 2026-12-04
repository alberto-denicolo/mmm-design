-- Weekly controls in long format: one row per dataset, geo, week and control.
-- depends_on: {{ ref('stg_pymc_marketing') }}
-- depends_on: {{ ref('stg_robyn') }}
-- depends_on: {{ ref('stg_meridian_national') }}
-- depends_on: {{ ref('stg_meridian_geo') }}
{%- set staged = [
    ('stg_pymc_marketing', 'pymc_marketing'),
    ('stg_robyn', 'robyn'),
    ('stg_meridian_national', 'meridian_national'),
    ('stg_meridian_geo', 'meridian_geo'),
] %}
{% for model, dataset in staged %}
{{ unpivot_prefix(model, dataset, 'control_', 'control', 'value') }}
{% if not loop.last %}union all{% endif %}
{% endfor %}
