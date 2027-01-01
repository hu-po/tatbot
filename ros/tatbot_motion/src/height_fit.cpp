#include "tatbot_motion/height_fit.hpp"
#include "tatbot_motion/median.hpp"

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace tatbot_motion {
namespace {
using Sparse = Eigen::SparseMatrix<double>;
using Kept = std::vector<uint8_t>;

constexpr double kKnot = 0.004;                       // m between two knots
constexpr double kStray = 0.0008;                     // m: a point farther off is left out of the next round
constexpr int kRounds = 4, kParts = 5;
constexpr double kNearlyBest = 1.1;                   // the stiffest field whose error on left-out points is within this of the best
constexpr double kTwoHolds = 10.0;                    // at least, for two holds: softer, one that leans or stands off bends the curve
constexpr std::array<double, 11> kStiffness = {1e4, 1e3, 1e2, 1e1, 1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6};

struct Sums { Sparse gram; Eigen::VectorXd rhs; double zz = 0.; };

class Fit {
 public:
  explicit Fit(const HeightPoints& p) : z_(p.at.col(2)), weight_(p.weight) {
    const RowMatX2d xy = p.at.leftCols<2>();
    const Eigen::RowVector2d low = xy.colwise().minCoeff(), high = xy.colwise().maxCoeff();
    extent_ = {low.x(), low.y(), high.x(), high.y()};
    int count[2];
    for (int i = 0; i < 2; ++i) {                     // at least one square of the grid
      const double middle = 0.5 * (extent_[i] + extent_[i + 2]);
      extent_[i] = std::min(extent_[i], middle - 0.5 * kKnot), extent_[i + 2] = std::max(extent_[i + 2], middle + 0.5 * kKnot);
      const double squares = std::ceil((extent_[i + 2] - extent_[i]) / kKnot - 1e-9);
      if (!(squares < 200.)) throw std::invalid_argument("the points spread over more than a page");
      count[i] = std::max(1, int(squares)) + 3;
    }
    cols_ = count[0], rows_ = count[1];
    const auto [column, basis] = heightfield_rows_impl(extent_, rows_, cols_, xy);
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(std::size_t(basis.size()));
    for (Eigen::Index i = 0; i < basis.rows(); ++i)
      for (Eigen::Index k = 0; k < basis.cols(); ++k) entries.emplace_back(i, column(i, k), basis(i, k));
    basis_.resize(z_.size(), rows_ * cols_);
    basis_.setFromTriplets(entries.begin(), entries.end());
    bend_ = heightfield_bending_impl(extent_, rows_, cols_).sparseView();
  }

  Sums sums(const Kept& kept) const {
    Eigen::VectorXd w = weight_;
    for (Eigen::Index i = 0; i < w.size(); ++i) w[i] *= kept[std::size_t(i)];
    const Eigen::VectorXd wz = w.cwiseProduct(z_);
    return {basis_.transpose() * w.asDiagonal() * basis_, basis_.transpose() * wz, wz.dot(z_)};
  }

  // Bending costs `stiffness` as much as missing the points.
  Eigen::VectorXd solve(const Sparse& gram, const Eigen::VectorXd& rhs, double stiffness) const {
    const double points = gram.diagonal().sum();
    Sparse own(gram.rows(), gram.cols());
    own.setIdentity();
    const Sparse all = gram + stiffness * points / bend_.diagonal().sum() * bend_ + 1e-12 * points / double(gram.rows()) * own;
    const Eigen::SimplicialLDLT<Sparse> solver(all);
    if (solver.info() != Eigen::Success) throw std::invalid_argument("the points carry no height field");
    Eigen::VectorXd out = solver.solve(rhs);
    if (!out.allFinite()) throw std::invalid_argument("the points carry no height field");
    return out;
  }

  // The points that lie on it: within kStray, or within the scatter of those used when that is larger.
  Kept on(const Eigen::VectorXd& coeffs, const Kept& used) const {
    const Eigen::VectorXd off = z_ - basis_ * coeffs;
    std::vector<double> own;
    for (Eigen::Index i = 0; i < off.size(); ++i)
      if (used[std::size_t(i)]) own.push_back(off[i]);
    const double most = std::max(kStray, 3. * 1.4826 * median_and_mad_inplace(own).second);
    Kept out(used.size());
    for (Eigen::Index i = 0; i < off.size(); ++i) out[std::size_t(i)] = std::abs(off[i]) < most;
    return out;
  }

  // How well each stiffness foretells the parts that were left out of it.
  double choose(const Kept& kept, const std::vector<int>& part) const {
    std::vector<Sums> parts;
    for (int k = 0; k < kParts; ++k) {
      Kept own(kept.size());
      for (std::size_t i = 0; i < own.size(); ++i) own[i] = kept[i] && part[i] == k;
      if (std::find(own.begin(), own.end(), 1) != own.end()) parts.push_back(sums(own));
    }
    if (parts.size() < 2) return kStiffness.front();
    Sums all = parts.front();
    for (std::size_t k = 1; k < parts.size(); ++k) all.gram += parts[k].gram, all.rhs += parts[k].rhs;
    std::array<double, kStiffness.size()> error{};
    for (std::size_t i = 0; i < kStiffness.size(); ++i)
      for (const auto& left_out : parts) {
        const Eigen::VectorXd c = solve(all.gram - left_out.gram, all.rhs - left_out.rhs, kStiffness[i]);
        error[i] += std::max(0., left_out.zz - 2. * c.dot(left_out.rhs) + c.dot(left_out.gram * c));
      }
    const double best = *std::min_element(error.begin(), error.end());
    for (std::size_t i = 0; i < kStiffness.size(); ++i)
      if (error[i] <= kNearlyBest * kNearlyBest * best) return kStiffness[i];
    throw std::invalid_argument("the points carry no height field");
  }

  MeasuredField field(const Eigen::VectorXd& coeffs, double stiffness) const {
    return {extent_, Eigen::Map<const RowMatXd>(coeffs.data(), rows_, cols_), stiffness};
  }

 private:
  Eigen::VectorXd z_, weight_;
  std::array<double, 4> extent_;
  int rows_ = 0, cols_ = 0;
  Eigen::SparseMatrix<double, Eigen::RowMajor> basis_;
  Sparse bend_;
};
}  // namespace

HeightFit fit_height(const HeightPoints& points, double softest) {
  const auto n = std::size_t(points.at.rows());
  if (n < 30 || !points.at.allFinite() || points.weight.size() != points.at.rows() || points.hold.size() != n)
    throw std::invalid_argument(std::to_string(n) + " points of skin are too few for a height field");
  const int holds = 1 + *std::max_element(points.hold.begin(), points.hold.end());
  std::vector<int> part(n);
  if (holds > 1) {
    std::transform(points.hold.begin(), points.hold.end(), part.begin(), [](int hold) { return hold % kParts; });
  } else {                                            // one hold: its points against each other
    std::mt19937 any(0);
    std::uniform_int_distribution<int> one_of(0, kParts - 1);
    for (auto& k : part) k = one_of(any);
  }
  const Fit fit(points);

  Kept kept(n, 1);
  double stiffness = std::max(softest, kTwoHolds);
  Eigen::VectorXd coeffs;
  for (int round = 0; round < kRounds; ++round) {
    // Two holds have nothing to choose by: each would be foretold by the other alone, best by a field too stiff for a limb.
    // Stray points make a field look better stiff than it is: choose again once they are out.
    if (holds != 2 && (round == 0 || (round == 1 && stiffness > 10. && std::find(kept.begin(), kept.end(), 0) != kept.end())))
      stiffness = std::max(softest, fit.choose(kept, part));
    const Sums all = fit.sums(kept);
    coeffs = fit.solve(all.gram, all.rhs, stiffness);
    kept = fit.on(coeffs, kept);
  }
  HeightFit out{fit.field(coeffs, stiffness), {}};
  for (int hold = 0; holds > 1 && hold < holds; ++hold) {
    Kept others(n);
    for (std::size_t i = 0; i < n; ++i) others[i] = points.hold[i] != hold;
    Kept used = others;
    for (int round = 0; round < kRounds; ++round) {
      const Sums rest = fit.sums(used);
      coeffs = fit.solve(rest.gram, rest.rhs, stiffness);
      used = fit.on(coeffs, used);
      for (std::size_t i = 0; i < n; ++i) used[i] = used[i] && others[i];
    }
    out.without.push_back(fit.field(coeffs, stiffness));
  }
  return out;
}

}  // namespace tatbot_motion
