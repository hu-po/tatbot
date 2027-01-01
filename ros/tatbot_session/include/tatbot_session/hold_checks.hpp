#pragma once
// May a page be fitted through these holds? The plan-time depth bound is measured from that fit, so a hold that read the table,
// or skin that moved, has to be found here: nothing later notices. Each answers none, or what is wrong.

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

namespace tatbot_session {

// Too few of the planned holds read skin, or those that did lie on one line.
std::optional<std::string> holds_missing(const std::vector<Eigen::Vector2d>& planned, const std::vector<Eigen::Vector2d>& read);

// Page frame: two holds whose heights cannot be of one skin.
std::optional<std::string> holds_apart(const std::vector<Eigen::Vector3d>& on_page);

// `missed`: how far each hold lies off the skin fitted through the others. Three holds or more.
std::optional<std::string> hold_astray(const std::vector<Eigen::Vector3d>& on_page, const std::vector<double>& missed);

}  // namespace tatbot_session
