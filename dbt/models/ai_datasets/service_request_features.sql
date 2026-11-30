-- ML feature dataset for Boston 311 overdue risk prediction.
-- One row per service request.
-- Labels are based on the latest recorded target close date.

with requests as (

    select *
    from {{ ref('fct_service_requests') }}

),

features as (

    select
        -- Metadata
        service_request_key,
        opened_at,
        opened_date,
        target_close_at,
        closed_at,
        is_closed,
        is_status_current,
        _loaded_at as source_loaded_at,

        -- Baseline features
        source_system,

        extract(month from opened_at)
            as opened_month,

        extract(dayofweek from opened_at)
            as opened_day_of_week,

        extract(hour from opened_at)
            as opened_hour,

        case
            when extract(dayofweek from opened_at) in (1, 7)
                then 1
            else 0
        end as is_weekend,

        -- Candidate categorical features
        coalesce(service_type, '(unknown)')
            as service_type,

        -- standardized type across legacy and new systems (service_type_map seed, PR #21)
        coalesce(service_type_std, '(unknown)')
            as service_type_std,

        coalesce(service_category, 'Unmapped')
            as service_category,

        coalesce(neighborhood_group, '(unknown)')
            as neighborhood_group,

        coalesce(report_source, '(unknown)')
            as report_source,

        -- Observation timestamp
        current_datetime('America/New_York')
            as observation_at

    from requests

    where opened_at is not null

),

labeled as (

    select
        *,

        case
            -- Missing or invalid target date
            when target_close_at is null then null

            when target_close_at <= opened_at then null

            -- Closed requests with known outcomes
            when is_closed
                and closed_at is not null
                and closed_at >= opened_at
                and closed_at <= observation_at
                then cast(closed_at > target_close_at as int64)

            -- Open requests observed after their deadline
            when not is_closed
                and is_status_current
                and datetime(
                    source_loaded_at,
                    'America/New_York'
                ) > target_close_at
                then 1

            -- Unknown outcome
            else null

        end as overdue_label

    from features

)

select
    *,

    -- Conservative estimate of label availability
    case
        when overdue_label is not null
            then datetime(
                source_loaded_at,
                'America/New_York'
            )
        else null
    end as label_available_at,

    overdue_label is not null as is_training_eligible

from labeled
