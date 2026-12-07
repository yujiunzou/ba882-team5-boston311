{{ config(materialized='table') }}

-- One row per service request: the neighborhood group whose City of Boston boundary contains the
-- request's location (spatial join), or the City's own label when the request has no usable location.
-- Legacy labels often follow ZIP codes or old service districts rather than neighborhood boundaries,
-- so this column is what maps and neighborhood comparisons should use. neighborhood_group is unchanged.
-- Materialized as a table so the spatial join runs once per build, not on every query.

with shapes as (
    select
        neighborhood_group,
        st_geogfromtext(boundary_wkt, make_valid => true) as boundary
    from {{ ref('neighborhood_boundaries') }}
),

requests as (
    select
        service_request_key,
        neighborhood_group,
        -- Boston's bounding box; anything outside it (or missing) is treated as having no location
        case
            when latitude between 42.22 and 42.41 and longitude between -71.20 and -70.98
                then st_geogpoint(longitude, latitude)
        end as location
    from {{ ref('int_service_requests_unified') }}
),

located as (
    select
        r.service_request_key,
        s.neighborhood_group as geo_group
    from requests as r
    join shapes as s
        on st_contains(s.boundary, r.location)
    -- a point exactly on a shared border could touch two shapes; keep one, deterministically
    qualify row_number() over (partition by r.service_request_key order by s.neighborhood_group) = 1
)

select
    r.service_request_key,
    coalesce(l.geo_group, r.neighborhood_group)               as neighborhood_geo,
    if(l.geo_group is not null, 'location', 'city label')      as neighborhood_geo_source
from requests as r
left join located as l
    on l.service_request_key = r.service_request_key
