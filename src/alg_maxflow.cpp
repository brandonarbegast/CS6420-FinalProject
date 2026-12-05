/******************************************************************************
 *  File: alg_maxflow.cpp
 *
 *  Implementation of FlowNetwork: Edmonds-Karp and Dinic's algorithm.
 ******************************************************************************/

#include "alg_maxflow.h"
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace
{
    using Clock = std::chrono::steady_clock;

    double seconds_since(Clock::time_point start)
    {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }
}

FlowNetwork::FlowNetwork(int num_nodes)
{
    reset(num_nodes);
}

void FlowNetwork::reset(int num_nodes)
{
    if (num_nodes < 0)
        throw std::invalid_argument("FlowNetwork: negative number of nodes");
    head_.assign((std::size_t)num_nodes, -1);
    next_.clear();
    to_.clear();
    cap_.clear();
    orig_.clear();
}

void FlowNetwork::reserve_arcs(std::size_t arcs)
{
    next_.reserve(arcs);
    to_.reserve(arcs);
    cap_.reserve(arcs);
    orig_.reserve(arcs);
}

int FlowNetwork::num_nodes() const { return (int)head_.size(); }

std::size_t FlowNetwork::num_arcs() const { return to_.size(); }

void FlowNetwork::add_edge(int u, int v, Cap cap, Cap reverse_cap)
{
    if (u < 0 || v < 0 || u >= num_nodes() || v >= num_nodes())
        throw std::invalid_argument("FlowNetwork::add_edge: node out of range");
    if (cap < 0 || reverse_cap < 0)
        throw std::invalid_argument("FlowNetwork::add_edge: negative capacity");

    // Arc u -> v (even index) and its reverse v -> u (odd index).
    to_.push_back(v);
    cap_.push_back(cap);
    orig_.push_back(cap);
    next_.push_back(head_[u]);
    head_[u] = (int)to_.size() - 1;

    to_.push_back(u);
    cap_.push_back(reverse_cap);
    orig_.push_back(reverse_cap);
    next_.push_back(head_[v]);
    head_[v] = (int)to_.size() - 1;
}

void FlowNetwork::check_terminals(int s, int t) const
{
    if (s < 0 || t < 0 || s >= num_nodes() || t >= num_nodes())
        throw std::invalid_argument("FlowNetwork: source or sink out of range");
    if (s == t)
        throw std::invalid_argument("FlowNetwork: source and sink must differ");
}

void FlowNetwork::restore()
{
    cap_ = orig_;
}

/*-----------------------------------------------------------------------
 * Edmonds-Karp: while the residual graph has a path from s to t, find the
 * SHORTEST one by BFS and push the bottleneck amount along it.
 * At most O(V * E) augmentations, each found in O(E): O(V * E^2).
 *---------------------------------------------------------------------*/
FlowNetwork::Stats FlowNetwork::edmonds_karp(int s, int t, double time_limit_seconds)
{
    check_terminals(s, t);

    Stats stats;
    const auto start = Clock::now();
    const int n = num_nodes();
    std::vector<int> parent_arc((std::size_t)n);
    std::vector<int> queue((std::size_t)n);

    while (true)
    {
        // BFS from s; parent_arc[v] is the arc used to reach v.
        std::fill(parent_arc.begin(), parent_arc.end(), -1);
        int front = 0, back = 0;
        queue[back++] = s;
        parent_arc[s] = -2; // marks s as visited

        bool reached = false;
        while (front < back && !reached)
        {
            int u = queue[front++];
            for (int e = head_[u]; e != -1; e = next_[e])
            {
                ++stats.edge_scans;
                int v = to_[e];
                if (cap_[e] > 0 && parent_arc[v] == -1)
                {
                    parent_arc[v] = e;
                    if (v == t)
                    {
                        reached = true;
                        break;
                    }
                    queue[back++] = v;
                }
            }
        }
        ++stats.phases;
        if (!reached)
            break; // no augmenting path: the flow is maximum

        // Bottleneck of the path, then push it.
        Cap bottleneck = std::numeric_limits<Cap>::max();
        for (int v = t; v != s; v = to_[parent_arc[v] ^ 1])
            bottleneck = std::min(bottleneck, cap_[parent_arc[v]]);
        for (int v = t; v != s; v = to_[parent_arc[v] ^ 1])
        {
            cap_[parent_arc[v]] -= bottleneck;
            cap_[parent_arc[v] ^ 1] += bottleneck;
        }
        stats.flow += bottleneck;
        ++stats.augmentations;

        if (time_limit_seconds > 0 && seconds_since(start) > time_limit_seconds)
        {
            stats.completed = false;
            break;
        }
    }

    stats.seconds = seconds_since(start);
    return stats;
}

/*-----------------------------------------------------------------------
 * Dinic: in each phase
 *   1. BFS from s labels every node with its distance (level) from s;
 *   2. a DFS then pushes flow only along arcs that go from level k to level
 *      k + 1, using a "current arc" pointer per node so no arc is scanned
 *      twice, until no such path is left (a blocking flow).
 * The distance from s to t strictly grows each phase, so there are at most
 * V phases, each O(V * E): O(V^2 * E).
 * The DFS is iterative (explicit path), so very deep level graphs cannot
 * overflow the call stack.
 *---------------------------------------------------------------------*/
FlowNetwork::Stats FlowNetwork::dinic(int s, int t)
{
    check_terminals(s, t);

    Stats stats;
    const auto start = Clock::now();
    const int n = num_nodes();
    std::vector<int> level((std::size_t)n);
    std::vector<int> current((std::size_t)n);
    std::vector<int> queue((std::size_t)n);
    std::vector<int> path; // arcs of the path from s to the node being explored

    while (true)
    {
        // Phase step 1: BFS levels.
        std::fill(level.begin(), level.end(), -1);
        int front = 0, back = 0;
        queue[back++] = s;
        level[s] = 0;
        while (front < back)
        {
            int u = queue[front++];
            for (int e = head_[u]; e != -1; e = next_[e])
            {
                ++stats.edge_scans;
                int v = to_[e];
                if (cap_[e] > 0 && level[v] < 0)
                {
                    level[v] = level[u] + 1;
                    queue[back++] = v;
                }
            }
        }
        if (level[t] < 0)
            break; // t is unreachable: the flow is maximum
        ++stats.phases;

        // Phase step 2: blocking flow by iterative DFS.
        current = head_;
        path.clear();
        int u = s;
        while (true)
        {
            if (u == t)
            {
                // Push the bottleneck along the path found.
                Cap bottleneck = std::numeric_limits<Cap>::max();
                for (int e : path)
                    bottleneck = std::min(bottleneck, cap_[e]);

                std::size_t first_saturated = path.size();
                for (std::size_t i = 0; i < path.size(); i++)
                {
                    cap_[path[i]] -= bottleneck;
                    cap_[path[i] ^ 1] += bottleneck;
                    if (cap_[path[i]] == 0 && first_saturated == path.size())
                        first_saturated = i;
                }
                stats.flow += bottleneck;
                ++stats.augmentations;

                // Resume from the tail of the first saturated arc.
                u = to_[path[first_saturated] ^ 1];
                path.resize(first_saturated);
                continue;
            }

            // Advance along an admissible arc (level goes up by exactly one).
            int& e = current[u];
            while (e != -1)
            {
                ++stats.edge_scans;
                if (cap_[e] > 0 && level[to_[e]] == level[u] + 1)
                    break;
                e = next_[e];
            }

            if (e != -1)
            {
                path.push_back(e);
                u = to_[e];
            }
            else
            {
                if (u == s)
                    break; // s has no admissible arc left: the blocking flow is complete
                level[u] = -1; // dead end: never enter u again in this phase
                int arc_into_u = path.back();
                path.pop_back();
                u = to_[arc_into_u ^ 1];
                current[u] = next_[current[u]]; // skip the arc that led into the dead end
            }
        }
    }

    stats.seconds = seconds_since(start);
    return stats;
}

std::vector<char> FlowNetwork::source_side(int s) const
{
    const int n = num_nodes();
    std::vector<char> reached((std::size_t)n, 0);
    std::vector<int> queue((std::size_t)n);
    int front = 0, back = 0;
    queue[back++] = s;
    reached[s] = 1;
    while (front < back)
    {
        int u = queue[front++];
        for (int e = head_[u]; e != -1; e = next_[e])
            if (cap_[e] > 0 && !reached[to_[e]])
            {
                reached[to_[e]] = 1;
                queue[back++] = to_[e];
            }
    }
    return reached;
}

FlowNetwork::Cap FlowNetwork::cut_capacity(const std::vector<char>& side) const
{
    Cap total = 0;
    for (std::size_t e = 0; e < to_.size(); e++)
    {
        int from = to_[e ^ 1], to = to_[e];
        if (side[(std::size_t)from] && !side[(std::size_t)to])
            total += orig_[e];
    }
    return total;
}