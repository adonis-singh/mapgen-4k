// Unit-rate Quaver four-key strain. Simultaneous hand clumps, direction changes,
// LN multipliers and continuity follow the reference implementation in rating_v6.
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <vector>

namespace {
struct Node {
    int t, end, hand, mask, next = -1, kind = 0, dt = 0;
    double strain = 1.;
};

struct Kernel {
    double table[4][331] = {};
    Kernel() {
        const double lo[] = {30, 40, 40, 30};
        const double hi[] = {230, 320, 330, 230};
        const double weight[] = {55, 68, 70, 56};
        const double power[] = {1.13, 1.17, 1.14, 1.13};
        for (int k = 0; k < 4; ++k)
            for (int t = 0; t < hi[k]; ++t)
                table[k][t] = 1. + (weight[k]-1.) * std::pow(1.-(t-lo[k])/(hi[k]-lo[k]), power[k]);
    }
};
const Kernel kernel;

double rating(const int *notes, int count, int start, int end, bool adjust,
              std::vector<Node>& nodes, std::vector<double>& bins) {
    if (count < 2) return 0.;
    nodes.clear();
    int last[2] = {-1, -1}, length = 0;
    for (int i = 0; i < count; ++i) {
        const int* r = notes + 3*i;
        const int t = r[0] - start, e = r[2] > r[0] ? std::min(r[2], end) - start : 0;
        const int h = r[1] >> 1, bit = 1 << (r[1] & 1);
        length = std::max({length, t, e});
        const int j = last[h];
        if (j >= 0 && t - nodes[j].t <= 8) {
            nodes[j].mask |= bit;
            continue;
        }
        if (j >= 0) nodes[j].next = int(nodes.size());
        last[h] = int(nodes.size());
        nodes.push_back({t, e, h, bit});
    }
    if (length <= 0) return 0.;
    const double nps = 1000. * count / length;
    const double floor = nps < 1 ? .4 : nps < 4 ? .266*nps + .134 : 1.;
    for (auto& cur : nodes) {
        if (cur.next < 0) continue;
        const auto& next = nodes[cur.next];
        cur.dt = next.t - cur.t;
        if (cur.mask == next.mask) cur.kind = 2;
        else if (cur.mask != 3 && next.mask != 3) cur.kind = 1;
        else cur.kind = (cur.mask & next.mask) ? 3 : 4;
        const double coeff = kernel.table[cur.kind-1][std::min(cur.dt, 330)];
        cur.strain = coeff == 0 ? floor : coeff;
    }
    int roll = 0, jack = 0, finish = 0;
    double total = 0.;
    for (auto& cur : nodes) {
        finish = std::max({finish, cur.t, cur.end});
        const auto* next = cur.next >= 0 ? &nodes[cur.next] : nullptr;
        bool manip = false;
        if (cur.kind == 1 && next->kind == 1 && nodes[next->next].mask == cur.mask) {
            const double ratio = double(std::max(cur.dt, next->dt)) / std::min(cur.dt, next->dt);
            if (ratio >= 2.) {
                cur.strain *= (1. - roll*.4/14.) / (1. + (ratio-1.)*.25);
                roll = std::min(14, roll + 1);
                manip = true;
            }
        }
        if (!manip) roll = std::max(0, roll - 1);
        if (cur.kind == 2 && next->kind == 2) {
            cur.strain *= (1. - .25 * std::clamp((176.4-cur.dt)/88.2, 0., 1.)) * (1.-.7*jack/6.);
            jack = std::min(6, jack + 1);
        } else jack = 0;
        if (cur.end > cur.t) {
            double ln = 1. + .6*(1.-std::clamp((153.7-cur.end+cur.t)/60., 0., 1.));
            if (next && next->t < cur.end-42 && next->t >= cur.t+42)
                ln *= next->end > cur.end + 42 ? 1. : next->end > 0 ? 1.3 : 1.05;
            cur.strain *= ln;
        }
        total += cur.strain;
    }
    const double base = total / nodes.size();
    bins.clear();
    size_t i = 0;
    for (int t = nodes[0].t; t < finish; t += 1000) {
        const auto begin = i;
        double s = 0.;
        while (i < nodes.size() && nodes[i].t < t+1000) s += nodes[i++].strain;
        bins.push_back(i > begin ? s/(i-begin) : 0.);
    }
    const auto top = size_t(bins.size() * .4);
    if (!top) return bins.empty() ? 0. : base;
    std::sort(bins.begin(), bins.end(), std::greater<double>());
    const double cutoff = std::accumulate(bins.begin(), bins.begin()+top, 0.) / top;
    if (cutoff <= 1e-9) return base;
    double cont = 0.;
    int pos = 0;
    for (const double x : bins) if (x > 0.) { cont += std::sqrt(x/cutoff); ++pos; }
    cont /= pos;
    double mod = cont > .85 ? std::clamp(1. - (cont-.85)/.15*.10, .90, 1.)
                             : std::clamp(1.05 - (cont-.60)/.25*.05, 1., 1.05);
    if (adjust) mod *= std::clamp(.75 + .25*std::sqrt(bins.size()*cont/60.), .75, 1.);
    return base * mod;
}
}

extern "C" double qss(const int* notes, int count, const int* starts, int windows, double* output) {
    std::vector<Node> nodes;
    std::vector<double> bins;
    nodes.reserve(count);
    double overall = rating(notes, count, 0, 2147483647, true, nodes, bins);
    int left = 0, right = 0;
    for (int i = 0; i < windows; ++i) {
        const int t = starts[i], end = t + 15000;
        while (left < count && notes[3*left] < t) ++left;
        while (right < count && notes[3*right] < end) ++right;
        output[i] = right-left < 16 ? 0. : rating(notes+3*left, right-left, t, end, false, nodes, bins);
    }
    return overall;
}
