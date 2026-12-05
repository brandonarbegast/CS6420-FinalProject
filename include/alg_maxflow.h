/******************************************************************************
 *  File: alg_maxflow.h
 *
 *  A flow network with two maximum-flow / minimum-cut algorithms, written
 *  from scratch (no flow library):
 *
 *    edmonds_karp - Ford-Fulkerson where every augmenting path is a SHORTEST
 *                   path found by breadth-first search.   O(V * E^2)
 *    dinic        - repeatedly builds a BFS "level graph" and pushes a
 *                   blocking flow through it with a depth-first search.
 *                                                        O(V^2 * E)
 *
 *  Capacities are integers (long long) so the answers are exact. After either
 *  algorithm runs, source_side() gives the source side of a minimum cut, and
 *  its capacity equals the maximum flow (max-flow min-cut theorem).
 *
 *  Used by the interactive image segmentation project: the minimum cut of the
 *  pixel graph is the optimal object / background labelling.
 ******************************************************************************/

#ifndef _ADV_ALG_MAXFLOW_H_
#define _ADV_ALG_MAXFLOW_H_

#include <cstddef>
#include <vector>

class FlowNetwork
{
public:
    using Cap = long long;

    // What an algorithm did, so the two can be compared fairly.
    struct Stats
    {
        Cap flow = 0;                 // value of the flow found
        long long augmentations = 0;  // augmenting paths used
        long long phases = 0;         // Dinic: level graphs built; Edmonds-Karp: BFS runs
        long long edge_scans = 0;     // arcs examined (a machine-independent measure of work)
        double seconds = 0;           // wall-clock time
        bool completed = true;        // false if Edmonds-Karp stopped at its time limit
    };

    explicit FlowNetwork(int num_nodes = 0);

    void reset(int num_nodes);          // empty network with this many nodes (0 .. n-1)
    void reserve_arcs(std::size_t arcs); // optional: avoids reallocations
    int num_nodes() const;
    std::size_t num_arcs() const;        // counts both directions of every edge

    // Adds an edge u -> v with capacity `cap`, and (optionally) a reverse
    // capacity v -> u, e.g. cap == reverse_cap for an undirected edge.
    void add_edge(int u, int v, Cap cap, Cap reverse_cap = 0);

    // Maximum flow from s to t. Throws std::invalid_argument if s == t or a
    // terminal is out of range. time_limit_seconds > 0 stops Edmonds-Karp early
    // (Stats::completed = false); Dinic always runs to completion.
    Stats edmonds_karp(int s, int t, double time_limit_seconds = 0.0);
    Stats dinic(int s, int t);

    // Nodes reachable from s in the residual graph: the source side of a minimum
    // cut. Only meaningful after an algorithm that completed.
    std::vector<char> source_side(int s) const;

    // Total ORIGINAL capacity of the arcs that go from the source side to the
    // other side. Equals the maximum flow when side comes from source_side().
    Cap cut_capacity(const std::vector<char>& side) const;

    // Throws the flow away (back to the original capacities), so another
    // algorithm can be run on the same network.
    void restore();

private:
    // Forward-star adjacency: arc e and arc e^1 are reverses of each other.
    std::vector<int> head_;  // first arc of each node, or -1
    std::vector<int> next_;  // next arc of the same node, or -1
    std::vector<int> to_;    // arc target
    std::vector<Cap> cap_;   // residual capacity (changes as flow is pushed)
    std::vector<Cap> orig_;  // original capacity

    void check_terminals(int s, int t) const;
};

#endif