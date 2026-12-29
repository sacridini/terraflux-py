// SPDX-License-Identifier: GPL-3.0-or-later
//
// The transportation problem of a compensation between sites: what each one needs, taken from what others offer over
// the pairs allowed, the most in all and, among the ways to do that, the least amount times cost.

#pragma once

#include <cstdint>

namespace opt {

/// The amounts moved over the pairs. `need` (buyers) and `offer` (sellers), 0 or more; the pairs of buyer i are
/// start[i]..start[i + 1], each with its seller and cost (0 or more); `flow` (a value per pair) is filled. Exact, by the
/// network simplex method on strongly feasible trees, with the unserved needs before the costs (no big M). Returns
/// the pivots done.
std::int64_t transport(const double* need, std::int64_t buyers, const double* offer, std::int64_t sellers,
                       const std::int64_t* start, const std::int32_t* seller, const double* cost, double* flow);

}  // namespace opt
