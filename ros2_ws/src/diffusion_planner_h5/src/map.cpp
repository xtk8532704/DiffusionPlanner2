// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "map.hpp"

#include <autoware_lanelet2_extension/projection/mgrs_projector.hpp>
#include <autoware_lanelet2_extension/projection/transverse_mercator_projector.hpp>

#include <lanelet2_io/Io.h>
#include <lanelet2_io/Projection.h>
#include <lanelet2_io/io_handlers/OsmHandler.h>
#include <lanelet2_projection/LocalCartesian.h>
#include <lanelet2_projection/UTM.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace diffusion_planner::h5
{
t4scene::MapData load_map(const std::filesystem::path & path)
{
  pugi::xml_document document;
  if (const auto loaded = document.load_file(path.c_str()); !loaded) {
    throw std::invalid_argument(
      "Cannot read Lanelet2 OSM " + path.string() + ": " + loaded.description());
  }
  const auto root = document.child("osm");
  lanelet::osm::Errors read_errors;
  auto osm = lanelet::osm::read(document, &read_errors);
  if (!read_errors.empty()) {
    throw std::invalid_argument(
      "Cannot read Lanelet2 OSM " + path.string() + ": " + read_errors.front());
  }
  if (!root || osm.nodes.empty()) {
    throw std::invalid_argument("Lanelet2 OSM has no points: " + path.string());
  }
  const auto info_path = path.parent_path() / "map_projector_info.yaml";
  const bool configured = std::filesystem::exists(info_path);
  const auto info = configured ? YAML::LoadFile(info_path.string()) : YAML::Node{};
  const bool has_gps = std::any_of(osm.nodes.begin(), osm.nodes.end(), [](const auto & item) {
    return item.second.point.lat != 0.0 || item.second.point.lon != 0.0;
  });
  const auto nodes = root.children("node");
  const bool has_elevation = std::all_of(nodes.begin(), nodes.end(), [](const auto & node) {
    return static_cast<bool>(node.find_child_by_attribute("tag", "k", "ele"));
  });
  const std::string kind =
    configured ? info["projector_type"].as<std::string>() : (has_gps ? "MGRS" : "Local");
  const lanelet::projection::SphericalMercatorProjector mercator(lanelet::Origin({0, 0, 0}));
  lanelet::ErrorMessages errors;
  const auto parse = [&](const lanelet::Projector & projector) {
    auto geometry = lanelet::io_handlers::OsmParser(projector).fromOsmFile(osm, errors);
    if (!errors.empty()) {
      throw std::invalid_argument(
        "Could not load Lanelet2 map " + path.string() + ": " + errors.front());
    }
    return geometry;
  };
  if (
    kind != "Local" && kind != "local" && kind != "MGRS" && kind != "TransverseMercator" &&
    kind != "LocalCartesian" && kind != "LocalCartesianUTM") {
    throw std::invalid_argument("Unsupported map projection " + kind + ": " + path.string());
  }
  lanelet::LaneletMapUPtr geometry;
  if (kind == "Local" || kind == "local") {
    const auto local_coordinates = [&](const lanelet::osm::Node & node) {
      const auto coordinate = [&](const char * key) {
        const auto tag = node.attributes.find(key);
        return tag == node.attributes.end() ? 0.0 : std::stod(tag->second);
      };
      return lanelet::BasicPoint3d(coordinate("local_x"), coordinate("local_y"), node.point.ele);
    };
    for (auto & [id, node] : osm.nodes) {
      node.point = mercator.reverse(local_coordinates(node));
    }
    geometry = parse(mercator);
    for (auto point : geometry->pointLayer) {
      point.basicPoint() = local_coordinates(osm.nodes.at(point.id()));
    }
  } else if (kind == "MGRS") {
    const auto first = root.child("node");
    lanelet::projection::MGRSProjector projector(
      lanelet::Origin({first.attribute("lat").as_double(), first.attribute("lon").as_double()}));
    if (configured && info["mgrs_grid"]) {
      projector.setMGRSCode(info["mgrs_grid"].as<std::string>());
    }
    geometry = parse(projector);
  } else {
    const auto coordinates = info["map_origin"];
    const lanelet::Origin origin(
      {coordinates["latitude"].as<double>(), coordinates["longitude"].as<double>(), 0.0});
    if (kind == "TransverseMercator") {
      // The old Python binding projected at a fixed scale, then scaled XY.
      constexpr double default_scale = 0.9996;
      const double scale = info["scale_factor"].as<float>(default_scale) / default_scale;
      if (!std::isfinite(scale) || scale <= 0.0) {
        throw std::invalid_argument("Invalid TransverseMercator scale: " + path.string());
      }
      geometry = parse(lanelet::projection::TransverseMercatorProjector(origin, default_scale));
      for (auto point : geometry->pointLayer) {
        point.x() *= scale;
        point.y() *= scale;
      }
    } else if (kind == "LocalCartesian") {
      geometry = parse(lanelet::projection::LocalCartesianProjector(origin));
    } else {
      geometry = parse(lanelet::projection::UtmProjector(origin));
    }
  }
  for (auto lane : geometry->laneletLayer) {
    lane.resetCache();
  }
  // Reproduce the T4Scene local-metre OSM import used by the original H5
  // exporter. Keep Lanelet2's topology normalization in memory.
  const auto projected_osm = lanelet::io_handlers::OsmWriter(mercator).toOsmFile(*geometry, errors);
  auto local = lanelet::io_handlers::OsmParser(mercator).fromOsmFile(*projected_osm, errors);
  if (!errors.empty()) {
    throw std::invalid_argument(
      "Could not normalize Lanelet2 map " + path.string() + ": " + errors.front());
  }
  auto ordered = std::make_shared<lanelet::LaneletMap>();
  for (auto point : local->pointLayer) {
    point.basicPoint() = geometry->pointLayer.get(point.id()).basicPoint();
    if (!point.basicPoint().allFinite()) {
      throw std::invalid_argument("Non-finite points in Lanelet2 map " + path.string());
    }
    ordered->add(point);
  }
  for (auto line : local->lineStringLayer) {
    ordered->add(line);
  }
  for (auto polygon : local->polygonLayer) {
    ordered->add(polygon);
  }
  for (auto rule : local->regulatoryElementLayer) {
    ordered->add(rule);
  }
  for (auto lane : local->laneletLayer) {
    lane.resetCache();
    auto original = geometry->laneletLayer.get(lane.id());
    if (original.hasCustomCenterline()) {
      auto line = original.centerline();
      auto imported = local->lineStringLayer.get(line.id());
      lane.setCenterline(imported.front().id() == line.front().id() ? imported : imported.invert());
    }
    ordered->add(lane);
  }
  for (auto area : local->areaLayer) {
    ordered->add(area);
  }
  t4scene::MapData result;
  result.lanelet_map = std::move(ordered);
  result.scope = t4scene::MapScope::Full;
  result.global_origin_3d = identity;
  result.has_elevation = has_elevation;
  return result;
}

}  // namespace diffusion_planner::h5
