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

extern "C" void peak_prominences(const double* x, int n, const long long* peaks, int n_peaks, double* out) {
    for (int idx = 0; idx < n_peaks; ++idx) {
        const int p = static_cast<int>(peaks[idx]);
        const double pv = x[p];
        double lmin = pv;
        for (int i = p - 1; i >= 0 && x[i] <= pv; --i) {
            if (x[i] < lmin) lmin = x[i];
        }
        double rmin = pv;
        for (int i = p + 1; i < n && x[i] <= pv; ++i) {
            if (x[i] < rmin) rmin = x[i];
        }
        out[idx] = pv - (lmin > rmin ? lmin : rmin);
    }
}

extern "C" void select_peak_distance(const long long* peaks, const long long* order, int n_peaks, int dist, unsigned char* keep) {
    for (int i = 0; i < n_peaks; ++i) keep[i] = 1;
    for (int i = n_peaks - 1; i >= 0; --i) {
        const int j = static_cast<int>(order[i]);
        if (!keep[j]) continue;
        const long long pj = peaks[j];
        for (int k = j - 1; k >= 0 && pj - peaks[k] < dist; --k) keep[k] = 0;
        for (int k = j + 1; k < n_peaks && peaks[k] - pj < dist; ++k) keep[k] = 0;
    }
}

extern "C" int encode_notes(const int* notes, int n, int duration, int finish, int* out_ms, short* out_tok) {
    if (n <= 0) return 0;
    constexpr int kTap = 1, kDown = 2, kUp = 3, kGap = 85, kRowGap = 24;
    struct Raw { int t, lane, tail; };
    std::vector<Raw> sorted_notes;
    sorted_notes.reserve(n);
    bool is_sorted = true;
    for (int i = 0; i < n; ++i) {
        Raw r{notes[3*i], notes[3*i + 1], notes[3*i + 2]};
        if (!sorted_notes.empty()) {
            const auto& p = sorted_notes.back();
            if (r.t < p.t || (r.t == p.t && (r.lane < p.lane || (r.lane == p.lane && r.tail < p.tail))))
                is_sorted = false;
        }
        sorted_notes.push_back(r);
    }
    if (!is_sorted) {
        std::sort(sorted_notes.begin(), sorted_notes.end(), [](const Raw& a, const Raw& b) {
            if (a.t != b.t) return a.t < b.t;
            if (a.lane != b.lane) return a.lane < b.lane;
            return a.tail < b.tail;
        });
    }
    std::vector<std::pair<int, short>> rows;
    rows.reserve(n);
    struct Head { int start, lane, tail; };
    std::vector<Head> heads;
    heads.reserve(n);
    for (const auto& r : sorted_notes) {
        if (r.t < 0 || r.t > duration) continue;
        if (rows.empty() || r.t - rows.back().first >= kRowGap)
            rows.push_back({r.t, 0});
        const int shift = 2 * r.lane;
        if (rows.back().second & (3 << shift)) continue;
        rows.back().second = static_cast<short>(rows.back().second | (kTap << shift));
        heads.push_back({rows.back().first, r.lane, r.tail});
    }
    int following[4] = {1000000000, 1000000000, 1000000000, 1000000000};
    struct Hold { int desired, start, latest, lane; };
    std::vector<Hold> holds;
    for (int idx = static_cast<int>(heads.size()) - 1; idx >= 0; --idx) {
        const auto& h = heads[idx];
        const int latest = std::min(finish, following[h.lane] - kGap);
        following[h.lane] = h.start;
        if (h.tail > h.start && latest >= h.start + kGap)
            holds.push_back({std::min(h.tail, latest), h.start, latest, h.lane});
    }
    std::sort(holds.begin(), holds.end(), [](const Hold& a, const Hold& b) {
        if (a.desired != b.desired) return a.desired < b.desired;
        if (a.start != b.start) return a.start < b.start;
        if (a.latest != b.latest) return a.latest < b.latest;
        return a.lane < b.lane;
    });
    for (const auto& h : holds) {
        const long long lo = static_cast<long long>(h.start) + kGap;
        const long long desired = std::max(lo, static_cast<long long>(h.desired));
        const long long latest = h.latest;
        auto it = std::lower_bound(rows.begin(), rows.end(), desired,
                                   [](const std::pair<int, short>& p, long long v) { return p.first < v; });
        const long long left = (it != rows.begin()) ? static_cast<long long>((it - 1)->first) : -1000000000LL;
        const long long right = (it != rows.end()) ? static_cast<long long>(it->first) : 1000000000LL;
        const bool ok_l = (it != rows.begin()) && left >= lo && left <= latest && std::abs(left - desired) < kRowGap;
        const bool ok_r = (it != rows.end()) && right >= lo && right <= latest && std::abs(right - desired) < kRowGap;
        int t_val = 0;
        if (ok_l || ok_r) {
            if (ok_l && (!ok_r || std::abs(left - desired) <= std::abs(right - desired))) {
                t_val = static_cast<int>(left);
                (it - 1)->second = static_cast<short>((it - 1)->second | (kUp << (2 * h.lane)));
            } else {
                t_val = static_cast<int>(right);
                it->second = static_cast<short>(it->second | (kUp << (2 * h.lane)));
            }
        } else if (std::max(lo, left + kRowGap) <= std::min(latest, right - kRowGap)) {
            t_val = static_cast<int>(std::max({lo, left + kRowGap, std::min({desired, latest, right - kRowGap})}));
            rows.insert(it, {t_val, static_cast<short>(kUp << (2 * h.lane))});
        } else {
            continue;
        }
        auto sit = std::lower_bound(rows.begin(), rows.end(), h.start,
                                    [](const std::pair<int, short>& p, int v) { return p.first < v; });
        sit->second = static_cast<short>(sit->second + ((kDown - kTap) << (2 * h.lane)));
    }
    const int count = static_cast<int>(rows.size());
    for (int i = 0; i < count; ++i) {
        out_ms[i] = rows[i].first;
        out_tok[i] = rows[i].second;
    }
    return count;
}
