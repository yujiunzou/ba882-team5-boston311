-- Extended feature dataset for Boston 311 overdue prediction.
-- Preserves V1 labels and baseline features.
-- Additional features support retrospective ablation experiments.

with baseline as (

    select *
    from {{ ref('service_request_features') }}

),

additional_features as (

    select
        service_request_key,

        -- Normalize ZIP codes to five digits.
        case
            when regexp_contains(
                trim(zip_code), r'^[0-9]{4,5}$'
            )
                then lpad(trim(zip_code), 5, '0')

            when regexp_contains(
                trim(zip_code), r'^[0-9]{5}-[0-9]{4}$'
            )
                then substr(trim(zip_code), 1, 5)

            else '(unknown)'
        end as zip_code,

        coalesce(
            nullif(trim(city_council_district), ''),
            '(unknown)'
        ) as city_council_district,

        coalesce(
            nullif(trim(department_name), ''),
            '(unknown)'
        ) as department,

        -- Recorded SLA duration in hours.
        case
            when target_close_at > opened_at
                then datetime_diff(
                    target_close_at,
                    opened_at,
                    second
                ) / 3600.0
            else null
        end as sla_hours

    from {{ ref('fct_service_requests') }}

)

select
    b.*,

    -- V2-A: Geographic and temporal features.
    coalesce(a.zip_code, '(unknown)') as zip_code,

    coalesce(
        a.city_council_district,
        '(unknown)'
    ) as city_council_district,

    concat(
        cast(b.opened_day_of_week as string),
        '_',
        lpad(
            cast(b.opened_hour as string),
            2,
            '0'
        )
    ) as weekday_hour,

    -- V2-B: Department feature.
    coalesce(
        a.department,
        '(unknown)'
    ) as department,

    -- V2-C: SLA feature.
    a.sla_hours

from baseline b

left join additional_features a
    on b.service_request_key = a.service_request_key
