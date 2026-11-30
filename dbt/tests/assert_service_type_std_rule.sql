-- service_type_std in the service_type_map seed follows the agreed naming rule:
-- new-system rows use their own name; a legacy row either keeps its own name
-- or points to a service type that exists in the new system.
select service_type_key, source_system, service_type, service_type_std
from {{ ref('service_type_map') }}
where (source_system = 'new' and service_type_std != service_type)
   or (source_system = 'legacy'
       and service_type_std != service_type
       and service_type_std not in (
           select service_type from {{ ref('service_type_map') }} where source_system = 'new'
       ))
