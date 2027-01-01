#pragma once
// The limb under the arm: where it was measured, and how high it may stand where it was not. The session has one of these. It is
// told of every page on stickers as soon as they are found, and forgets it when the arm has come to rest: until then the limb
// still lies there. All of it stands in a file too, for a session that starts with the arm in the air.
#include "types.hpp"

namespace tatbot::native {
// The skin under a point of the base frame: which way is up there, and how far over it the point stands. Beside what was measured
// the skin goes on by its slope at the edge, as the strokes there are planned.
struct Over { Eigen::Vector3d up; double height_m; };
Over over(const Page& page, const Eigen::Vector3d& point);
// A design is flat, and its lengths are kept as it is laid over the curved skin: so, seen square to the page, its points come to lie
// closer to the middle. Where in the page's plane, and back. On a flat page they are the same.
tatbot_motion::RowMatX2d on_plane(const Page& page, const Rows& print_xy);
tatbot_motion::RowMatX2d on_print(const Page& page, const Rows& plane_xy);
// So far over a place of a limb whose skin leans like that, the tip is over all of the limb.
double over_all_m(const Eigen::Vector3d& up);

class Limb {
 public:
  explicit Limb(std::string file);
  void read();                                        // the file as it is now: somebody may have removed it
  void lies(const Page& page);                        // as it was read last. A flat page that stack.yaml places is no limb
  void gone();
  // A sticker that the overhead camera sees while no limb is known. Nobody has measured what carries it, so nothing is refused for it,
  // but the ways over the top go over that too.
  void shows(const Eigen::Matrix<double, 4, 3>& sticker);
  bool known() const { return page_ || !lost_.empty(); }   // one lies there, also when nobody can read where
  // Base z over which the tip may go anywhere: well over the highest that the limb can be. -infinity: nobody saw one. +infinity: the
  // file is there and nobody can read it, so a limb lies there and nobody knows where.
  double ceiling() const;
  std::optional<double> height(const Eigen::Vector3d& point) const;   // over the skin. none: nobody measured it there
  std::string describe() const;                       // for whoever has to free the arm: what is known, and the file
 private:
  std::string file_;
  std::optional<Page> page_;
  double top_m_ = -std::numeric_limits<double>::infinity();   // base z: no part of it stands higher
  std::string lost_;                                  // why the file cannot be read
};
}  // namespace tatbot::native
