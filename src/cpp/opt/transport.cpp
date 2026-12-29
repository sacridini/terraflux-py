// SPDX-License-Identifier: GPL-3.0-or-later

#include "opt/transport.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace opt {

namespace {

using i64 = std::int64_t;
using i32 = std::int32_t;

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A cost in two orders: what goes unserved, then the cost of what is moved.
struct Cost {
    i64 unserved = 0;
    double moved = 0.0;
};

/// Buyers send what they need to the root, through a seller (as much as it offers) or straight, unserved.
class Simplex {
public:
    Simplex(const double* need, i64 buyers, const double* offer, i64 sellers, const i64* start, const i32* seller,
            const double* cost, double* flow)
        : nb_(buyers), ns_(sellers), m_(start[buyers]), root_(buyers + sellers), offer_(offer), seller_(seller),
          cost_(cost), pair_flow_(flow), buyer_(static_cast<std::size_t>(m_)),
          state_(static_cast<std::size_t>(m_ + root_), 1), root_flow_(static_cast<std::size_t>(root_), 0.0) {
        const auto n = static_cast<std::size_t>(root_ + 1);
        parent_.assign(n, root_);
        pred_.resize(n);
        up_.assign(n, 1);
        depth_.assign(n, 1);
        potential_.resize(n);
        first_.assign(n, -1);
        next_.assign(n, -1);
        prev_.assign(n, -1);
        parent_[at(root_)] = -1;
        depth_[at(root_)] = 0;
        double most = 0.0;
        for (i64 i = 0; i < nb_; ++i) {
            for (i64 e = start[i]; e < start[i + 1]; ++e) {
                buyer_[at(e)] = static_cast<i32>(i);
                most = std::max(most, cost_[e]);
            }
        }
        std::fill(flow, flow + m_, 0.0);
        eps_ = 1e-12 * std::max(most, 1e-300);
        for (i64 v = 0; v < root_; ++v) {
            pred_[at(v)] = m_ + v;
            state_[at(m_ + v)] = 0;
            potential_[at(v)] = Cost{v < nb_ ? -1 : 0, 0.0};
            if (v < nb_) root_flow_[at(v)] = need[v];
            link(v, root_);
        }
    }

    i64 run() {
        const i64 arcs = m_ + root_;
        const i64 block = std::max<i64>(static_cast<i64>(std::sqrt(static_cast<double>(arcs))), 32);
        const i64 most = 400 * (arcs + 1000);
        i64 from = 0, pivots = 0;
        for (;;) {
            // the arc with the best reduced cost of a block, the blocks in turn
            i64 enter = -1, seen = 0;
            Cost best{0, -eps_};
            while (seen < arcs) {
                const i64 end = std::min(seen + block, arcs);
                for (; seen < end; ++seen) {
                    const i64 e = from;
                    if (++from == arcs) from = 0;
                    const int s = state_[at(e)];
                    if (s == 0) continue;
                    const Cost r = reduced(e);
                    const Cost gain{s * r.unserved, s * r.moved};
                    if (gain.unserved < best.unserved || (gain.unserved == best.unserved && gain.moved < best.moved)) {
                        best = gain;
                        enter = e;
                    }
                }
                if (enter >= 0) break;
            }
            if (enter < 0) return pivots;
            if (++pivots > most) throw std::runtime_error("the transportation problem did not converge");
            pivot(enter);
        }
    }

private:
    static std::size_t at(i64 k) { return static_cast<std::size_t>(k); }
    i64 tail(i64 e) const { return e < m_ ? buyer_[at(e)] : e - m_; }
    i64 head(i64 e) const { return e < m_ ? nb_ + seller_[e] : root_; }
    Cost price(i64 e) const { return e < m_ ? Cost{0, cost_[e]} : Cost{e - m_ < nb_ ? 1 : 0, 0.0}; }
    double room(i64 e) const { return e >= m_ + nb_ ? offer_[e - m_ - nb_] : kInf; }
    double& flow(i64 e) { return e < m_ ? pair_flow_[e] : root_flow_[at(e - m_)]; }

    Cost reduced(i64 e) const {
        const Cost c = price(e), &a = potential_[at(tail(e))], &b = potential_[at(head(e))];
        return {c.unserved + a.unserved - b.unserved, c.moved + a.moved - b.moved};
    }

    void link(i64 v, i64 p) {
        parent_[at(v)] = p;
        prev_[at(v)] = -1;
        next_[at(v)] = first_[at(p)];
        if (first_[at(p)] >= 0) prev_[at(first_[at(p)])] = v;
        first_[at(p)] = v;
    }

    void unlink(i64 v) {
        const i64 a = prev_[at(v)], b = next_[at(v)];
        if (a >= 0) next_[at(a)] = b;
        else first_[at(parent_[at(v)])] = b;
        if (b >= 0) prev_[at(b)] = a;
    }

    void pivot(i64 enter) {
        const int dir = state_[at(enter)];
        const i64 a = dir > 0 ? tail(enter) : head(enter), b = dir > 0 ? head(enter) : tail(enter);
        i64 u = a, v = b;
        while (u != v) {
            if (depth_[at(u)] >= depth_[at(v)]) u = parent_[at(u)];
            else v = parent_[at(v)];
        }
        const i64 join = u;
        // the flow goes a -> b over the entering arc, up from b to the join and down to a; the last arc met that
        // blocks it, from the join on, leaves (the tree stays strongly feasible: no cycling)
        double delta = room(enter);
        i64 out = -1;
        bool on_a = false, grows = false;
        for (i64 w = a; w != join; w = parent_[at(w)]) {
            const i64 e = pred_[at(w)];
            const bool more = !up_[at(w)];
            const double d = more ? room(e) - flow(e) : flow(e);
            if (d < delta) delta = d, out = w, on_a = true, grows = more;
        }
        for (i64 w = b; w != join; w = parent_[at(w)]) {
            const i64 e = pred_[at(w)];
            const bool more = up_[at(w)] != 0;
            const double d = more ? room(e) - flow(e) : flow(e);
            if (d <= delta) delta = d, out = w, on_a = false, grows = more;
        }
        if (delta > 0) {
            flow(enter) += dir * delta;
            for (i64 w = a; w != join; w = parent_[at(w)]) {
                double& f = flow(pred_[at(w)]);
                f = std::max(up_[at(w)] ? f - delta : f + delta, 0.0);
            }
            for (i64 w = b; w != join; w = parent_[at(w)]) {
                double& f = flow(pred_[at(w)]);
                f = std::max(up_[at(w)] ? f + delta : f - delta, 0.0);
            }
        }
        if (out < 0) {    // from one bound to the other
            flow(enter) = dir > 0 ? room(enter) : 0.0;
            state_[at(enter)] = static_cast<signed char>(-dir);
            return;
        }
        const i64 leave = pred_[at(out)];
        flow(leave) = grows ? room(leave) : 0.0;
        state_[at(leave)] = grows ? -1 : 1;
        state_[at(enter)] = 0;
        // the subtree under the leaving arc hangs from the entering one: its path to there turned over
        i64 child = on_a ? a : b, under = on_a ? b : a, arc = enter;
        const i64 top = child;
        for (;;) {
            const i64 old = parent_[at(child)], old_arc = pred_[at(child)];
            unlink(child);
            link(child, under);
            pred_[at(child)] = arc;
            up_[at(child)] = tail(arc) == child ? 1 : 0;
            if (child == out) break;
            under = child;
            child = old;
            arc = old_arc;
        }
        stack_.assign(1, top);
        while (!stack_.empty()) {
            const i64 w = stack_.back();
            stack_.pop_back();
            const i64 p = parent_[at(w)];
            const Cost c = price(pred_[at(w)]), &q = potential_[at(p)];
            const int s = up_[at(w)] ? -1 : 1;
            potential_[at(w)] = {q.unserved + s * c.unserved, q.moved + s * c.moved};
            depth_[at(w)] = depth_[at(p)] + 1;
            for (i64 k = first_[at(w)]; k >= 0; k = next_[at(k)]) stack_.push_back(k);
        }
    }

    i64 nb_, ns_, m_, root_;
    const double* offer_;
    const i32* seller_;
    const double* cost_;
    double* pair_flow_;
    double eps_ = 0.0;
    std::vector<i32> buyer_;
    std::vector<signed char> state_;    // 0 in the tree, 1 at no flow, -1 at all it takes
    std::vector<double> root_flow_;
    std::vector<i64> parent_, pred_, depth_, first_, next_, prev_, stack_;
    std::vector<signed char> up_;    // the arc to the parent goes up
    std::vector<Cost> potential_;
};

}  // namespace

std::int64_t transport(const double* need, i64 buyers, const double* offer, i64 sellers, const i64* start,
                       const i32* seller, const double* cost, double* flow) {
    if (buyers <= 0 || start[buyers] == 0) return 0;
    return Simplex(need, buyers, offer, sellers, start, seller, cost, flow).run();
}

}  // namespace opt
