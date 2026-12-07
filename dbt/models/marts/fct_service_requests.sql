-- One row per service request across both systems.
-- Joins to dims: service_type_key -> dim_service_type, department_name -> dim_department,
-- neighborhood_group -> dim_neighborhood. neighborhood_geo is the neighborhood by request location.
select
    concat(i.source_system, ':', coalesce(i.service_type, '(unknown)')) as service_type_key,
    i.*,
    g.neighborhood_geo,
    g.neighborhood_geo_source
from {{ ref('int_service_requests_unified') }} as i
-- neighborhood by location (City boundaries); neighborhood_group keeps the City's own label
left join {{ ref('int_request_neighborhood_geo') }} as g
    on g.service_request_key = i.service_request_key
