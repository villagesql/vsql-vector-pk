# Runs the probe queries of hnsw_neighbour_cache.test and stores each one's
# result ids, in scan order, in table r under pass $pass. Query 0 sits at
# [10, 10, 10, 10], where the rows inserted late in the test are; the others
# sit among the first rows.
--disable_query_log
--let $q = 0
while ($q <= 20)
{
  --let $vec = [10, 10, 10, 10]
  if ($q > 0)
  {
    --let $vec = `SELECT CONCAT('[', SIN($q * 1.7), ', ', COS($q * 0.9), ', ', SIN($q * 0.4), ', ', COS($q * 2.1), ']')`
  }
  --eval INSERT INTO r SELECT $q, '$pass', JSON_ARRAYAGG(id) FROM (SELECT id FROM t ORDER BY L2_DISTANCE(v, SVECTOR::FROM_STRING('$vec')) LIMIT 10) k
  --inc $q
}
--enable_query_log
