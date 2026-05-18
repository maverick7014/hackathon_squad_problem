#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <random>
#include <cmath>

#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")

using namespace std;

// Configuration Constants
const double TIME_LIMIT = 0.95; 

int main() {
    // 0. FAST I/O SETUP
    ios_base::sync_with_stdio(false);
    cin.tie(NULL);

    auto start_time = chrono::steady_clock::now();

    int N, M;
    if (!(cin >> N >> M)) return 0;

    vector<long long> weight(N);
    double total_weight = 0.0;
    for (int i = 0; i < N; ++i) {
        cin >> weight[i];
        total_weight += weight[i];
    }

    // 1. INPUT + GRAPH BUILDING
    vector<vector<int>> adj(N);
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        u--; v--; // Convert to 0-based indexing
        adj[u].push_back(v);
        adj[v].push_back(u);
    }

    // Memory optimization: shrink excess capacity
    for (int i = 0; i < N; ++i) {
        adj[i].shrink_to_fit();
    }

    // 2. GRAPH REDUCTION / PREPROCESSING
    vector<uint8_t> locked(N, 0);
    vector<uint8_t> in_team(N, 0);
    vector<int> conflicts_count(N, 0); 
    long long current_score = 0;

    // Isolate Degree-0 nodes
    for (int i = 0; i < N; ++i) {
        if (adj[i].empty()) {
            locked[i] = 1;
            in_team[i] = 1;
            current_score += weight[i];
        }
    }
    
    vector<int> active_nodes;
    for (int i = 0; i < N; ++i) {
        if (!locked[i]) active_nodes.push_back(i);
    }
    if (active_nodes.empty()) { // If no active nodes, output and exit immediately
        cout << current_score << "\n";
        bool first = true;
        for (int i = 0; i < N; ++i) {
            if (in_team[i]) {
                if (!first) cout << " ";
                cout << (i + 1);
                first = false;
            }
        }
        cout << "\n";
        return 0;
    }

    // 3. INITIAL GREEDY SOLUTION (Skill / Degree heuristic)
    vector<int> order(N);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) {
        double ratioA = (double)weight[a] / (adj[a].size() + 1.0);
        double ratioB = (double)weight[b] / (adj[b].size() + 1.0);
        if (ratioA != ratioB) return ratioA > ratioB;
        return weight[a] > weight[b]; 
    });

    for (int u : order) {
        if (locked[u]) continue; 
        if (conflicts_count[u] == 0) {
            in_team[u] = 1;
            current_score += weight[u];
            for (int v : adj[u]) conflicts_count[v]++;
        }
    }

    long long best_score = current_score;
    vector<uint8_t> best_team = in_team;

    // 4. LOCAL SEARCH + SIMULATED ANNEALING
    mt19937 rng(1337);
    uniform_real_distribution<double> dist01(0.0, 1.0);
    uniform_int_distribution<int> distNode(0, N - 1);

    double T0 = (total_weight / N) * 0.5; 
    if (T0 < 1.0) T0 = 1.0; 
    double Tf = 1e-3; 
    double T = T0;

    int iter = 0;
    while (true) {
        // Reduced clock check frequency since sparse graph loops run extremely fast
        if ((iter & 4095) == 0) {
            auto now = chrono::steady_clock::now();
            double elapsed = chrono::duration<double>(now - start_time).count();
            if (elapsed > TIME_LIMIT) break; 
            T = T0 * pow(Tf / T0, elapsed / TIME_LIMIT);
        }
        iter++;

        int u = distNode(rng);
        if (locked[u]) continue;

        long long delta = 0;
        vector<int> to_remove;
        
        if (!in_team[u]) {
            delta = weight[u];
            for (int v : adj[u]) {
                if (in_team[v]) {
                    delta -= weight[v];
                    to_remove.push_back(v);
                }
            }
        } else {
            delta = -weight[u];
            to_remove.push_back(u);
        }

        if (delta > 0 || exp((double)delta / T) > dist01(rng)) {
            if (in_team[u]) {
                in_team[u] = 0;
                for (int v : adj[u]) conflicts_count[v]--;
                current_score += delta;
            } else {
                for (int w : to_remove) {
                    in_team[w] = 0;
                    for (int v : adj[w]) conflicts_count[v]--;
                }
                in_team[u] = 1;
                for (int v : adj[u]) conflicts_count[v]++;
                current_score += delta;
            }

            if (current_score > best_score) {
                best_score = current_score;
                best_team = in_team;
            }
        }
    }

    // 5. FINAL OUTPUT
    cout << best_score << "\n";
    bool first = true;
    for (int i = 0; i < N; ++i) {
        if (best_team[i]) {
            if (!first) cout << " ";
            cout << (i + 1);
            first = false;
        }
    }
    cout << "\n";

    return 0;
}