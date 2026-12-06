// Pure lease/ownership tests; no ROS initialization, processes or motion.
#include "../src/semantic_search_protocol.hpp"
#include <cassert>
#include <iostream>
using tb3_frontier_exploration::SemanticSearchLease;
int main()
{
  SemanticSearchLease lease;
  auto msg = [](const char * id, int revision, bool active=true) {
      return nlohmann::json{{"task_id",id},{"task_revision",revision},{"active",active},
        {"map_epoch",0},{"mode","semantic"}}.dump();
    };
  assert(lease.update(msg("task1",1), 10., false));
  assert(lease.new_task && lease.fresh(12.));
  assert(lease.owns("observation-semantic-task1-1-0-1"));
  assert(!lease.owns("observation-semantic-task1-0-0-1"));
  assert(!lease.fresh(9.) && !lease.fresh(15.1));
  assert(!lease.update("{}", 20., false) && !lease.fresh(20.));
  assert(!lease.update(msg("task1",0), 21., false));
  assert(lease.update(msg("task1",2), 22., true) && !lease.new_task);
  assert(!lease.update(msg("task2",0), 23., true));
  assert(lease.update(msg("task1",2,false), 24., true) && !lease.fresh(24.));
  assert(lease.update(R"({"task_id":"task1","task_revision":2,"active":false})",24.5,true));
  assert(!lease.enabled);
  assert(lease.update(msg("task2",0), 25., false) && lease.new_task);
  assert(!lease.update(msg("task1",3), 26., false));
  SemanticSearchLease inspection;
  auto inspect = nlohmann::json{{"task_id","prep"},{"task_revision",0},{"active",true},
    {"map_epoch",0},{"started_stamp_ns",100},{"inspection_targets",nlohmann::json::array({
      {{"entity_id","entity_0"},{"occurrence_id","occurrence_0"}}})}};
  assert(inspection.update(inspect.dump(),30.,false));
  assert(inspection.reserve_initial_inspection(31.));
  assert(inspection.update(inspect.dump(),34.,false));
  assert(inspection.reserve_initial_inspection(35.9));
  assert(!inspection.reserve_initial_inspection(36.));
  assert(inspection.update(inspect.dump(),40.,false));
  assert(!inspection.reserve_initial_inspection(40.));  // No heartbeat renewal.
  inspect["started_stamp_ns"]=200;
  assert(inspection.update(inspect.dump(),41.,false));
  assert(inspection.reserve_initial_inspection(41.));
  assert(!inspection.reserve_initial_inspection(46.1));  // Stale lease.
  SemanticSearchLease region;
  assert(region.update(msg("region",0),10.,false));
  assert(!region.reserve_initial_inspection(10.));  // Unanchored SEARCH keeps fallback.
  SemanticSearchLease anchored;
  auto known = nlohmann::json::parse(msg("known",0));
  known["started_stamp_ns"] = 300;
  known["reference_status"] = "SUPPORTED";
  known["reference"] = {{"object_id","entity_0"},{"position",{0.,1.}},
    {"observation_ids",{"view_0:box:table"}}};
  assert(anchored.update(known.dump(),50.,false));
  assert(anchored.reserve_initial_inspection(50.));
  known["geometry_version"] = 8;
  assert(anchored.update(known.dump(),54.,false));
  assert(anchored.reserve_initial_inspection(54.9));
  assert(!anchored.reserve_initial_inspection(55.));  // No heartbeat/map renewal.
  known["started_stamp_ns"] = 400;
  known["reference_status"] = "UNKNOWN";
  assert(anchored.update(known.dump(),56.,false));
  assert(!anchored.reserve_initial_inspection(56.));
  known["reference_status"] = "SUPPORTED";
  known["reference"]["observation_ids"] = nlohmann::json::array();
  assert(anchored.update(known.dump(),57.,false));
  assert(!anchored.reserve_initial_inspection(57.));  // No ungrounded anchor.
  known["reference"]["observation_ids"] = {"view_0:box:table"};
  known["mode"] = "geometric";
  assert(anchored.update(known.dump(),58.,false));
  assert(!anchored.reserve_initial_inspection(58.));
  std::cout << "semantic search lease checks passed\n";
}
