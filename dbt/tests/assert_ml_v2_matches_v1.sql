with baseline as (

    select *
    from {{ ref('service_request_features') }}

),

extended as (

    select * except (
        zip_code,
        city_council_district,
        weekday_hour,
        department,
        sla_hours
    )
    from {{ ref('service_request_features_v2') }}

)

select
    coalesce(
        b.service_request_key,
        e.service_request_key
    ) as service_request_key

from baseline b

full outer join extended e
    on b.service_request_key = e.service_request_key

where
    b.service_request_key is null
    or e.service_request_key is null
    or to_json_string(b) != to_json_string(e)
