#pragma once
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include "observation_protocol.hpp"

namespace tb3_frontier_exploration
{
// A lease changes proposal priority, never authorizes motion without the
// unchanged observation geometry, Nav2 readiness and ownership checks.
class SemanticSearchLease
{
public:
  bool update(const std::string & text, double wall, bool observation_active)
  {
    try {
      if (text.size() > 16384 || !std::isfinite(wall)) {return false;}
      const auto j = nlohmann::json::parse(text);
      if (!j.is_object() || !j.contains("active") || !j["active"].is_boolean() ||
        !j.contains("task_id") || !j["task_id"].is_string() ||
        !j.contains("task_revision") || !j["task_revision"].is_number_integer()) {return false;}
      const auto id = j["task_id"].get<std::string>();
      const auto revision = j["task_revision"].get<int64_t>();
      if (!observation_id_valid(id) || id.size() > 80 || revision < 0 ||
        retired_.count(id)) {return false;}
      const auto mode = j.value("mode", std::string("semantic"));
      if (mode != "semantic" && mode != "geometric") {return false;}
      const bool active = j["active"].get<bool>();
      if (active && (!j.contains("map_epoch") || !j["map_epoch"].is_number_integer() ||
        j["map_epoch"].get<int64_t>() < 0)) {return false;}
      if (id == task_id && revision < task_revision) {return false;}
      if (!task_id.empty() && id != task_id) {
        if (!active || observation_active || retired_.size() >= 128) {return false;}
        retired_.insert(task_id);
      }
      const auto phase = j.value("started_stamp_ns", int64_t(0));
      if (id != task_id || revision != task_revision || phase != phase_started_ns_) {
        inspection_wait_started_ = -1.;
      }
      phase_started_ns_ = phase;
      const bool concrete_inspection = j.contains("inspection_targets") &&
        j["inspection_targets"].is_array() && !j["inspection_targets"].empty();
      // A supported-anchor region SEARCH also needs time to produce its first
      // scoped proposal before ordinary frontier motion takes the idle slot.
      // Unknown-reference/geometric fallback keeps the existing behavior.
      bool anchored_search = false;
      if (mode == "semantic" && j.value("reference_status", std::string("NONE")) == "SUPPORTED" &&
        j.contains("reference") && j["reference"].is_object())
      {
        const auto & ref = j["reference"];
        anchored_search = ref.contains("object_id") && ref["object_id"].is_string() &&
          observation_id_valid(ref["object_id"].get<std::string>()) &&
          ref.contains("position") && ref["position"].is_array() && ref["position"].size() == 2 &&
          ref["position"][0].is_number() && ref["position"][1].is_number() &&
          std::isfinite(ref["position"][0].get<double>()) && std::isfinite(ref["position"][1].get<double>()) &&
          ref.contains("observation_ids") && ref["observation_ids"].is_array() &&
          !ref["observation_ids"].empty();
      }
      inspection = active && (concrete_inspection || anchored_search);
      new_task = id != task_id;
      task_id = id; task_revision = revision; enabled = active; received_wall = wall;
      prefix = "observation-semantic-" + id + "-" + std::to_string(revision) + "-";
      return true;
    } catch (const std::exception &) {return false;}
  }

  bool fresh(double wall) const
  {return enabled && wall >= received_wall && wall-received_wall <= 5.;}

  // Called only after the executive has confirmed idle/safety/readiness.
  // A first proposal may arrive one planning tick after the owner is enabled.
  // Hold this finite slot instead of immediately starting another frontier.
  // Heartbeats, proposal expiry and geometry versions never renew it.
  bool reserve_initial_inspection(double wall)
  {
    if (!fresh(wall) || !inspection) {return false;}
    if (inspection_wait_started_ < 0.) {inspection_wait_started_ = wall;}
    return wall >= inspection_wait_started_ && wall-inspection_wait_started_ < 5.;
  }

  bool owns(const std::string & request) const
  {return !prefix.empty() && request.rfind(prefix, 0) == 0;}

  std::string task_id, prefix;
  int64_t task_revision{0};
  bool enabled{false}, new_task{false}, inspection{false};
  double received_wall{-1e30};
private:
  std::set<std::string> retired_;
  int64_t phase_started_ns_{0};
  double inspection_wait_started_{-1.};
};
}  // namespace tb3_frontier_exploration
