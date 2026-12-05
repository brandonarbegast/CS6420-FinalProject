#define CATCH_CONFIG_MAIN // Tells Catch2 to provide a main() function
#include <catch2/catch_all.hpp>
#include <random>
#include <vector>

#include "alg_maxflow.h"

using namespace std;
using Cap = FlowNetwork::Cap;

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------

struct Edge
{
    int u, v;
    Cap cap;
};

static FlowNetwork build(int n, const vector<Edge>& edges)
{
    FlowNetwork net(n);
    for (const Edge& e : edges)
        net.add_edge(e.u, e.v, e.cap);
    return net;
}

// The true minimum cut by trying every way to split the nodes into a source
// side (containing s) and a sink side (containing t). Only for tiny graphs.
static Cap brute_force_min_cut(int n, const vector<Edge>& edges, int s, int t)
{
    Cap best = numeric_limits<Cap>::max();
    for (unsigned mask = 0; mask < (1u << n); mask++)
    {
        if (!(mask >> s & 1) || (mask >> t & 1))
            continue;
        Cap cut = 0;
        for (const Edge& e : edges)
            if ((mask >> e.u & 1) && !(mask >> e.v & 1))
                cut += e.cap;
        best = min(best, cut);
    }
    return best;
}

// A width x height grid with random undirected edges, plus a source joined to
// the left column and a sink joined to the right column (like an image graph).
static FlowNetwork grid_network(int width, int height, mt19937& rng, int& s, int& t)
{
    uniform_int_distribution<int> cap(1, 50);
    const int n = width * height;
    s = n;
    t = n + 1;
    FlowNetwork net(n + 2);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            int p = y * width + x;
            if (x + 1 < width)
            {
                Cap c = cap(rng);
                net.add_edge(p, p + 1, c, c);
            }
            if (y + 1 < height)
            {
                Cap c = cap(rng);
                net.add_edge(p, p + width, c, c);
            }
            if (x == 0)
                net.add_edge(s, p, 1000);
            if (x == width - 1)
                net.add_edge(p, t, 1000);
        }
    return net;
}

// ---------------------------------------------------------------------
// Known answers
// ---------------------------------------------------------------------

TEST_CASE("The textbook network (CLRS) has maximum flow 23", "[maxflow][example]")
{
    // Nodes: s=0, v1=1, v2=2, v3=3, v4=4, t=5.
    vector<Edge> edges = { { 0, 1, 16 },{ 0, 2, 13 },{ 1, 2, 10 },{ 2, 1, 4 },{ 1, 3, 12 },
                          { 3, 2, 9 },{ 2, 4, 14 },{ 4, 3, 7 },{ 3, 5, 20 },{ 4, 5, 4 } };

    SECTION("Dinic")
    {
        FlowNetwork net = build(6, edges);
        CHECK(net.dinic(0, 5).flow == 23);
    }

    SECTION("Edmonds-Karp")
    {
        FlowNetwork net = build(6, edges);
        CHECK(net.edmonds_karp(0, 5).flow == 23);
    }
}

TEST_CASE("The minimum cut has the same capacity as the maximum flow", "[maxflow][mincut]")
{
    vector<Edge> edges = { { 0, 1, 16 },{ 0, 2, 13 },{ 1, 2, 10 },{ 2, 1, 4 },{ 1, 3, 12 },
                          { 3, 2, 9 },{ 2, 4, 14 },{ 4, 3, 7 },{ 3, 5, 20 },{ 4, 5, 4 } };
    FlowNetwork net = build(6, edges);
    FlowNetwork::Stats stats = net.dinic(0, 5);

    vector<char> side = net.source_side(0);
    CHECK(side[0]);   // s is on the source side
    CHECK(!side[5]);  // t is not
    CHECK(net.cut_capacity(side) == stats.flow);
    CHECK(stats.flow == 23);
}

// ---------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------

TEST_CASE("Small and degenerate networks", "[maxflow][edge-cases]")
{
    SECTION("no path from s to t gives flow 0")
    {
        FlowNetwork net = build(4, { { 0, 1, 5 },{ 2, 3, 5 } });
        CHECK(net.dinic(0, 3).flow == 0);
        net.restore();
        CHECK(net.edmonds_karp(0, 3).flow == 0);
    }

    SECTION("a single edge")
    {
        FlowNetwork net = build(2, { { 0, 1, 7 } });
        CHECK(net.dinic(0, 1).flow == 7);
    }

    SECTION("parallel edges add up")
    {
        FlowNetwork net = build(2, { { 0, 1, 3 },{ 0, 1, 4 },{ 0, 1, 5 } });
        CHECK(net.dinic(0, 1).flow == 12);
    }

    SECTION("a zero-capacity edge carries nothing")
    {
        FlowNetwork net = build(3, { { 0, 1, 0 },{ 1, 2, 10 },{ 0, 2, 3 } });
        CHECK(net.edmonds_karp(0, 2).flow == 3);
    }

    SECTION("an undirected edge (capacity both ways) can be used in either direction")
    {
        FlowNetwork forward(2), backward(2);
        forward.add_edge(0, 1, 6, 6);
        backward.add_edge(0, 1, 6, 6);
        CHECK(forward.dinic(0, 1).flow == 6);
        CHECK(backward.dinic(1, 0).flow == 6);
    }

    SECTION("the bottleneck decides the flow")
    {
        FlowNetwork net = build(4, { { 0, 1, 100 },{ 1, 2, 1 },{ 2, 3, 100 } });
        CHECK(net.dinic(0, 3).flow == 1);
    }

    SECTION("invalid terminals are rejected")
    {
        FlowNetwork net = build(3, { { 0, 1, 1 } });
        CHECK_THROWS_AS(net.dinic(1, 1), std::invalid_argument);
        CHECK_THROWS_AS(net.edmonds_karp(0, 7), std::invalid_argument);
        CHECK_THROWS_AS(net.add_edge(0, 9, 1), std::invalid_argument);
        CHECK_THROWS_AS(net.add_edge(0, 1, -1), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------
// Correctness against an independent answer
// ---------------------------------------------------------------------

TEST_CASE("Both algorithms equal the brute-force minimum cut on random graphs", "[maxflow][random]")
{
    mt19937 rng(2025);

    for (int trial = 0; trial < 200; trial++)
    {
        int n = 4 + trial % 6; // 4..9 nodes
        uniform_int_distribution<int> node(0, n - 1), cap(0, 20);
        vector<Edge> edges;
        for (int i = 0; i < 3 * n; i++)
        {
            int u = node(rng), v = node(rng);
            if (u != v)
                edges.push_back({ u, v, cap(rng) });
        }
        const int s = 0, t = n - 1;
        Cap expected = brute_force_min_cut(n, edges, s, t);

        FlowNetwork a = build(n, edges), b = build(n, edges);
        REQUIRE(a.dinic(s, t).flow == expected);
        REQUIRE(b.edmonds_karp(s, t).flow == expected);

        // The cut found from the residual graph is itself a minimum cut.
        vector<char> side = a.source_side(s);
        REQUIRE(a.cut_capacity(side) == expected);
    }
}

TEST_CASE("Dinic and Edmonds-Karp agree on image-like grid graphs", "[maxflow][grid]")
{
    mt19937 rng(7);

    for (int trial = 0; trial < 10; trial++)
    {
        int s, t;
        FlowNetwork dinic_net = grid_network(12 + trial, 9 + trial, rng, s, t);
        FlowNetwork ek_net = dinic_net; // same graph, separate flow state

        FlowNetwork::Stats d = dinic_net.dinic(s, t);
        FlowNetwork::Stats e = ek_net.edmonds_karp(s, t);

        REQUIRE(d.flow == e.flow);
        REQUIRE(d.completed);
        REQUIRE(e.completed);

        // The set of nodes reachable from s in the residual graph is the SAME
        // for every maximum flow, so both algorithms must find the same cut.
        REQUIRE(dinic_net.source_side(s) == ek_net.source_side(s));
        REQUIRE(dinic_net.cut_capacity(dinic_net.source_side(s)) == d.flow);
    }
}

// ---------------------------------------------------------------------
// Behaviour of the API
// ---------------------------------------------------------------------

TEST_CASE("restore() lets a second algorithm run on the same network", "[maxflow][restore]")
{
    mt19937 rng(11);
    int s, t;
    FlowNetwork net = grid_network(15, 10, rng, s, t);

    Cap first = net.edmonds_karp(s, t).flow;
    CHECK(net.dinic(s, t).flow == 0); // already maximum: nothing more to push

    net.restore();
    CHECK(net.dinic(s, t).flow == first); // original capacities are back
}

TEST_CASE("Edmonds-Karp can be stopped by a time limit, Dinic cannot", "[maxflow][time-limit]")
{
    // 400 separate paths: Edmonds-Karp needs 400 augmentations.
    const int paths = 400;
    FlowNetwork net(paths + 2);
    for (int i = 0; i < paths; i++)
    {
        net.add_edge(0, 1 + i, 1);
        net.add_edge(1 + i, paths + 1, 1);
    }
    FlowNetwork copy = net;

    FlowNetwork::Stats limited = net.edmonds_karp(0, paths + 1, 1e-12);
    CHECK(!limited.completed);
    CHECK(limited.flow < paths);

    FlowNetwork::Stats dinic = copy.dinic(0, paths + 1);
    CHECK(dinic.completed);
    CHECK(dinic.flow == paths);
}

TEST_CASE("Statistics are recorded", "[maxflow][stats]")
{
    mt19937 rng(3);
    int s, t;
    FlowNetwork net = grid_network(10, 10, rng, s, t);
    FlowNetwork::Stats stats = net.dinic(s, t);

    CHECK(stats.flow > 0);
    CHECK(stats.augmentations > 0);
    CHECK(stats.phases > 0);
    CHECK(stats.edge_scans > 0);
    CHECK(stats.seconds >= 0.0);
}