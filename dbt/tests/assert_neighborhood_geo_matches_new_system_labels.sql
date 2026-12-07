-- The new 311 system assigns neighborhoods by location, so its labels should agree with the spatial
-- join almost always (99.6% when this was added). Fails (returns a row) if agreement drops below 98%,
-- which would point to a boundary, coordinate or mapping problem.
select
    countif(f.neighborhood_geo = f.neighborhood_group) / count(*) as agreement
from {{ ref('fct_service_requests') }} as f
where f.source_system = 'new'
  and f.neighborhood_geo_source = 'location'
  and f.neighborhood_group in (select distinct neighborhood_group from {{ ref('neighborhood_boundaries') }})
having countif(f.neighborhood_geo = f.neighborhood_group) / count(*) < 0.98
