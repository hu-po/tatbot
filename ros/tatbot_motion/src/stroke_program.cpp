#include "tatbot_motion/stroke_settings.hpp"
#include "page_json.hpp"

#include <cmath>
#include <set>

namespace tatbot_motion {
namespace {
namespace json = boost::json;
using std::invalid_argument;
using std::string;

const json::value& required(const json::object& object, const char* key) {
  if (const auto* value = object.if_contains(key)) return *value;
  throw invalid_argument(string("malformed program (KeyError: '") + key + "')");
}

double number(const json::value& value, const string& error) {
  if (!value.is_number()) throw invalid_argument(error);
  const double result = value.to_number<double>();
  if (!std::isfinite(result)) throw invalid_argument(error);
  return result;
}

double positive(const json::value& value, const string& name) {
  const auto error = name + " must be a finite positive number";
  const auto result = number(value, error);
  if (result <= 0.) throw invalid_argument(error);
  return result;
}

string identifier(const json::value& value, const string& name = "op id") {
  constexpr auto chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const auto id = value.is_string() ? string(value.as_string()) : string();
  if (id.empty() || id.size() > 100 || id.find_first_of(chars) != 0 ||
      id.find_first_not_of(string(chars) + "_-") != string::npos)
    throw invalid_argument(name + " must be an identifier");
  return id;
}

std::optional<double> optional_number(const json::object& obj, const char* key) {
  const auto* value = obj.if_contains(key);
  if (!value || value->is_null()) return {};
  return number(*value, string(key) + " must be a finite number");
}

bool needleless(const json::object& obj) {
  const auto* value = obj.if_contains("needleless");
  if (!value || value->is_null()) return false;
  if (!value->is_bool()) throw invalid_argument("needleless must be boolean");
  return value->as_bool();
}

PenTool saved_tool(const json::object& obj, const string& id, bool riding) {
  PenTool tool;
  tool.name = identifier(required(obj, "id"), "tool id");
  tool.tube_end = obj.contains("contact_reference") && obj.at("contact_reference") == "tube_end";
  const auto distance = [&](const char* key, bool needed) -> std::optional<double> {
    if (needed) return positive(required(obj, key), id + ": a riding tool's " + key) / 1000.;
    const auto mm = optional_number(obj, key);
    if (mm) return *mm / 1000.;
    return {};
  };
  tool.stroke_m = distance("stroke_mm", riding);
  tool.tip_out_at_top_m = distance("tip_out_at_top_mm", riding && !tool.tube_end);
  tool.needle_reach_mm = optional_number(obj, "needle_reach_mm");
  tool.fade_lift_mm = optional_number(obj, "fade_lift_mm");
  return tool;
}

StrokeResource read_resource(const json::value& value) {
  if (!value.is_object()) throw invalid_argument("expected a program resource object");
  const auto& obj = value.as_object();
  StrokeResource resource;
  resource.id = identifier(required(obj, "id"), "resource id");
  const auto& mode = required(obj, "pen_mode");
  if (mode != "press" && mode != "ride" && mode != "hover")
    throw invalid_argument(resource.id + ": pen_mode must be press, ride or hover");
  resource.pen_mode = string(mode.as_string());
  const auto& tool = required(obj, "tool");
  if (!tool.is_object()) throw invalid_argument(resource.id + ": expected a tool object");
  resource.tool = saved_tool(tool.as_object(), resource.id, mode == "ride");
  resource.needleless = needleless(obj);
  resource.tool_needleless = needleless(tool.as_object());
  if (const auto* fraction = obj.if_contains("ride_fraction")) {
    resource.ride_fraction = positive(*fraction, "ride_fraction");
    if (*resource.ride_fraction >= 2.) throw invalid_argument(resource.id + ": ride_fraction must be in (0, 2)");
  }
  if (const auto* height = obj.if_contains("hover_height_m")) {
    const bool passive = resource.needleless || resource.tool_needleless;
    if (mode == "hover") resource.hover_height_m = positive(*height, "hover_height_m");
    if (!resource.hover_height_m || *resource.hover_height_m < (passive ? .0005 : .003) ||
        *resource.hover_height_m > .020)
      throw invalid_argument(resource.id + ": hover_height_m is a hover resource's, " + (passive ? "0.5" : "3") +
                             "-20 mm");
  }
  return resource;
}

RowMatX2d polyline(const json::value& value, const string& id) {
  const string error = "stroke " + id + " needs a finite 2D polyline";
  if (!value.is_array() || value.as_array().size() < 2) throw invalid_argument(error);
  const auto& points = value.as_array();
  RowMatX2d out(points.size(), 2);
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!points[i].is_array() || points[i].as_array().size() != 2) throw invalid_argument(error);
    const auto& pair = points[i].as_array();
    out(i, 0) = number(pair[0], error);
    out(i, 1) = number(pair[1], error);
  }
  return out;
}

Eigen::VectorXd shares(const json::value& value, const StrokeOperation& op) {
  const string error = "stroke " + op.id + " needs one deposition in [0, 1] per point";
  if (!value.is_array() || value.as_array().size() != static_cast<std::size_t>(op.points_m.rows()))
    throw invalid_argument(error);
  Eigen::VectorXd out(op.points_m.rows());
  for (Eigen::Index i = 0; i < out.size(); ++i) {
    out[i] = number(value.as_array()[i], error);
    if (out[i] < 0. || out[i] > 1.) throw invalid_argument(error);
  }
  return out;
}

StrokeOperation read_stroke(const json::object& obj, const string& id, bool blend) {
  StrokeOperation op;
  op.id = id;
  op.points_m = polyline(required(obj, "points_m"), id);
  if (const auto* values = obj.if_contains("deposition")) op.deposition = shares(*values, op);
  if (const auto* closed = obj.if_contains("closed")) {
    if (!closed->is_bool()) throw invalid_argument("stroke " + id + ": closed must be boolean");
    op.closed = closed->as_bool();
  }
  if (blend) {
    const auto* width = obj.if_contains("generation_width_m");
    // A zero width disables blending in the motion adapter. JSON integer
    // and floating-point zero must agree, including negative zero.
    if (width && !width->is_null() && !(width->is_number() && width->to_number<double>() == 0.))
      op.generation_width_m = positive(*width, "stroke " + id + ": generation_width_m");
  }
  return op;
}

StrokeProgram read_program(const json::object& program, const MotionConfig& motion) {
  if (!program.contains("format") || program.at("format") != "tatbot-program")
    throw invalid_argument("expected a tatbot-program");
  const auto* version = program.if_contains("version");
  if (!version || !version->is_int64() || version->as_int64() != 2)
    throw invalid_argument("unsupported tatbot-program version " + (version ? json::serialize(*version) : "None") +
                           "; this stack executes version 2: prepare it again");
  StrokeProgram result;
  result.draw_speed_m_s = positive(required(program, "draw_speed_m_s"), "draw_speed_m_s");
  if (const auto* resources = program.if_contains("resources")) {
    if (!resources->is_array()) throw invalid_argument("expected an array of program resources");
    for (const auto& entry : resources->as_array()) {
      auto resource = read_resource(entry);
      const auto id = resource.id;
      if (!result.resources.emplace(id, std::move(resource)).second)
        throw invalid_argument("resource " + id + " is declared twice");
    }
  }
  const auto& ops = required(program, "ops");
  if (!ops.is_array()) throw invalid_argument("expected an array of program operations");
  std::set<string> seen;
  for (const auto& value : ops.as_array()) {
    if (!value.is_object()) throw invalid_argument("expected a program operation object");
    const auto& obj = value.as_object();
    const auto id = identifier(required(obj, "id"));
    if (!seen.insert(id).second) throw invalid_argument("op " + id + " appears twice");
    if (required(obj, "op") != "stroke") continue;
    auto stroke = read_stroke(obj, id, motion.corners_blend_radius_m > 0.);
    if (program.contains("resources")) {
      const auto& key = required(obj, "resource_id");
      if (!key.is_string() || !result.resources.count(string(key.as_string())))
        throw invalid_argument("op " + id + " names no resource of the program");
      result.resource_ids.emplace(id, string(key.as_string()));
      const auto& resource = result.resource_for(id);
      if (stroke.deposition && !(resource.tool.fade_lift_mm.value_or(0.) > 0.))
        throw invalid_argument(resource.id + ": the fade_lift_mm of a tool drawing deposition must be a finite positive number");
    }
    result.strokes.emplace(id, std::move(stroke));
  }
  return result;
}

}  // namespace

StrokeProgram parse_stroke_program(std::string_view text, const MotionConfig& motion) {
  return read_program(parse_json_object(text, "expected a tatbot-program"), motion);
}

StrokeProgram parse_stroke_program(std::string_view text, const MotionConfig& motion, StrokeSettings& settings) {
  const auto doc = parse_json_object(text, "expected a tatbot-program");
  auto program = read_program(doc, motion);
  std::optional<string> ends;
  if (const auto* field = doc.if_contains("draw_ends")) {
    if (*field != "fly" && *field != "stop") throw invalid_argument("draw_ends must be one of stop, fly");
    ends = string(field->as_string());
  }
  const auto* page = doc.if_contains("page");
  if (page && !page->is_object()) throw invalid_argument("expected a program page object");
  const auto* heading = page ? page->as_object().if_contains("heading_deg") : nullptr;
  if (heading) number(*heading, "page.heading_deg must be a finite angle in degrees");
  settings.draw_ends = std::move(ends);
  settings.heading_requested = heading != nullptr;
  return program;
}

const StrokeResource& StrokeProgram::resource_for(const string& id) const {
  const auto key = resource_ids.find(id);
  if (key == resource_ids.end()) throw invalid_argument("op " + id + " names no resource of the program");
  return resources.at(key->second);
}

StrokePlanInputs StrokeProgram::inputs(const MotionConfig& motion, const string& id, StrokeOptions options,
                                       std::optional<RowMatX2d> corrected) const {
  const auto it = strokes.find(id);
  if (it == strokes.end()) throw invalid_argument("expected a stroke operation: " + id);
  auto op = it->second;
  if (corrected) {
    if (options.design_points_m) throw invalid_argument("ambiguous stroke design addresses");
    options.design_points_m = std::move(op.points_m);
    op.points_m = std::move(*corrected);
  }
  if (options.speed_m_s == 0.) options.speed_m_s = draw_speed_m_s;
  return build_stroke_inputs(motion, std::move(op), std::move(options));
}

}  // namespace tatbot_motion
