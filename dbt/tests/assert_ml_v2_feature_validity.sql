select
    service_request_key,
    zip_code,
    weekday_hour,
    sla_hours

from {{ ref('service_request_features_v2') }}

where
    (
        zip_code != '(unknown)'
        and not regexp_contains(zip_code, r'^[0-9]{5}$')
    )

    or not regexp_contains(
        weekday_hour,
        r'^[1-7]_([01][0-9]|2[0-3])$'
    )

    or (
        sla_hours is not null
        and sla_hours <= 0
    )
