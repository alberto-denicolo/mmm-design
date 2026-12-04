{#
  Long format of every column of a staging model whose name starts with
  `prefix`: one row per dataset, geo, week and column, with the prefix
  stripped from the column name.
#}
{% macro unpivot_prefix(model, dataset, prefix, name_column, value_column) %}
    {%- if not execute -%}
        select null as dataset
    {%- else -%}
    {%- set columns = adapter.get_columns_in_relation(ref(model)) -%}
    {%- set picked = [] -%}
    {%- for col in columns if col.name.startswith(prefix) -%}
        {%- do picked.append(col.name) -%}
    {%- endfor -%}
    {%- for name in picked %}
    select
        '{{ dataset }}' as dataset,
        geo,
        week,
        '{{ name[prefix | length:] }}' as {{ name_column }},
        {{ name }} as {{ value_column }}
    from {{ ref(model) }}
    {% if not loop.last %}union all{% endif %}
    {%- endfor %}
    {%- endif %}
{% endmacro %}
