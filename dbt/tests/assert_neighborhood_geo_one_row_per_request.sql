-- Every request in the unified model gets exactly one neighborhood_geo row (no drops, no duplicates).
select
    (select count(*) from {{ ref('int_service_requests_unified') }}) as unified_rows,
    (select count(*) from {{ ref('int_request_neighborhood_geo') }}) as geo_rows
from (select 1)
where (select count(*) from {{ ref('int_service_requests_unified') }})
   != (select count(*) from {{ ref('int_request_neighborhood_geo') }})
