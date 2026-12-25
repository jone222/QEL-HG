#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>
#include <omp.h>

struct FactIndex {
    std::array<int, 3> sizes;
    std::vector<std::array<int, 3>> facts;
    std::array<std::vector<std::vector<int>>, 3> pairs;
    std::array<std::vector<std::vector<int>>, 3> endpoints;
    std::unordered_map<int64_t, int> lookup;

    int64_t key(const std::array<int, 3>& query) const {
        return (static_cast<int64_t>(query[0]) * sizes[1] + query[1]) * sizes[2] + query[2];
    }

    int pair_code(int first, int second) const {
        if (first > second) std::swap(first, second);
        if (first == 0 && second == 1) return 0;
        if (first == 1 && second == 2) return 1;
        return 2;
    }

    int pair_key(int code, const std::array<int, 3>& query) const {
        if (code == 0) return query[0] * sizes[1] + query[1];
        if (code == 1) return query[1] * sizes[2] + query[2];
        return query[0] * sizes[2] + query[2];
    }

    FactIndex(const int64_t* values, int count, const int64_t* counts, int seed) {
        for (int role = 0; role < 3; ++role) {
            sizes[role] = static_cast<int>(counts[role]);
            endpoints[role].resize(sizes[role]);
        }
        pairs[0].resize(sizes[0] * sizes[1]);
        pairs[1].resize(sizes[1] * sizes[2]);
        pairs[2].resize(sizes[0] * sizes[2]);
        facts.resize(count);
        lookup.reserve(count * 2);
        for (int index = 0; index < count; ++index) {
            for (int role = 0; role < 3; ++role) facts[index][role] = static_cast<int>(values[3 * index + role]);
            lookup.emplace(key(facts[index]), index);
        }
        std::vector<int> ordering(count);
        std::iota(ordering.begin(), ordering.end(), 0);
        std::mt19937 generator(seed);
        std::shuffle(ordering.begin(), ordering.end(), generator);
        for (int index : ordering) {
            const auto& fact = facts[index];
            for (int role = 0; role < 3; ++role) {
                endpoints[role][fact[role]].push_back(index);
                pairs[role][pair_key(role, fact)].push_back(index);
            }
        }
    }

    void retrieve(const std::array<int, 3>& query, int width, int32_t* output, const uint8_t* batch_blocked = nullptr,
                  bool strict_relations = false) const {
        std::fill(output, output + width, -1);
        const auto self = lookup.find(key(query));
        const int blocked = self == lookup.end() ? -1 : self->second;
        auto excluded = [&](int fact) {
            const auto& candidate = facts[fact];
            bool same_dm = candidate[0] == query[0] && candidate[1] == query[1];
            bool same_ms = candidate[1] == query[1] && candidate[2] == query[2];
            return fact == blocked || (batch_blocked && batch_blocked[fact]) ||
                   (strict_relations && (same_dm || same_ms));
        };
        std::vector<int> motifs;
        motifs.reserve(36);
        for (int center = 0; center < 3; ++center) {
            int first = (center + 1) % 3;
            int second = (center + 2) % 3;
            int first_code = pair_code(center, first);
            int second_code = pair_code(center, second);
            const auto& first_pool = pairs[first_code][pair_key(first_code, query)];
            const auto& second_pool = pairs[second_code][pair_key(second_code, query)];
            int first_expanded = 0;
            for (int first_fact : first_pool) {
                if (excluded(first_fact)) continue;
                if (++first_expanded > 2) break;
                int second_expanded = 0;
                for (int second_fact : second_pool) {
                    if (excluded(second_fact)) continue;
                    if (++second_expanded > 2) break;
                    std::array<int, 3> middle = query;
                    middle[first] = facts[second_fact][first];
                    middle[second] = facts[first_fact][second];
                    const auto found = lookup.find(key(middle));
                    if (found == lookup.end() || excluded(found->second)) continue;
                    if (first_fact == second_fact || first_fact == found->second || second_fact == found->second) continue;
                    motifs.push_back(first_fact);
                    motifs.push_back(second_fact);
                    motifs.push_back(found->second);
                }
            }
        }
        std::array<const std::vector<int>*, 7> pools;
        for (int code = 0; code < 3; ++code) pools[code] = &pairs[code][pair_key(code, query)];
        pools[3] = &motifs;
        for (int role = 0; role < 3; ++role) pools[role + 4] = &endpoints[role][query[role]];
        std::array<size_t, 7> positions{};
        int used = 0;
        auto append_from = [&](int channel) {
            const auto& pool = *pools[channel];
            while (positions[channel] < pool.size()) {
                int proposal = pool[positions[channel]++];
                if (excluded(proposal) || std::find(output, output + used, proposal) != output + used) continue;
                output[used++] = proposal;
                return true;
            }
            return false;
        };
        int first_quota = std::min(width, 32);
        for (int round = 0; round < 8 && used < first_quota; ++round) {
            for (int channel = 0; channel < 4 && used < first_quota; ++channel) append_from(channel);
        }
        for (int round = 0; round < 3 && used < width; ++round) {
            for (int channel = 4; channel < 7 && used < width; ++channel) append_from(channel);
        }
        bool progress = true;
        while (used < width && progress) {
            progress = false;
            for (int channel = 0; channel < 7 && used < width; ++channel) progress = append_from(channel) || progress;
        }
    }
};

extern "C" {
void* tc_create(const int64_t* facts, int count, const int64_t* sizes, int seed) {
    return new FactIndex(facts, count, sizes, seed);
}

void tc_destroy(void* pointer) {
    delete static_cast<FactIndex*>(pointer);
}

void tc_retrieve(void* pointer, const int64_t* queries, int count, int width, int threads, int32_t* output) {
    const auto* index = static_cast<const FactIndex*>(pointer);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row = 0; row < count; ++row) {
        std::array<int, 3> query;
        for (int role = 0; role < 3; ++role) query[role] = static_cast<int>(queries[3 * row + role]);
        index->retrieve(query, width, output + static_cast<int64_t>(row) * width);
    }
}

void tc_retrieve_blocked(void* pointer, const int64_t* queries, int count, int width, int threads,
                         const int64_t* blocked, int blocked_count, int32_t* output) {
    const auto* index = static_cast<const FactIndex*>(pointer);
    std::vector<uint8_t> blocked_mask(index->facts.size(), 0);
    for (int position = 0; position < blocked_count; ++position) blocked_mask[blocked[position]] = 1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row = 0; row < count; ++row) {
        std::array<int, 3> query;
        for (int role = 0; role < 3; ++role) query[role] = static_cast<int>(queries[3 * row + role]);
        index->retrieve(query, width, output + static_cast<int64_t>(row) * width, blocked_mask.data());
    }
}

void tc_retrieve_relations(void* pointer, const int64_t* queries, int count, int width, int threads,
                            const int64_t* blocked, int blocked_count, int32_t* output) {
    const auto* index = static_cast<const FactIndex*>(pointer);
    std::vector<uint8_t> blocked_mask(index->facts.size(), 0);
    for (int position = 0; position < blocked_count; ++position) blocked_mask[blocked[position]] = 1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int row = 0; row < count; ++row) {
        std::array<int, 3> query;
        for (int role = 0; role < 3; ++role) query[role] = static_cast<int>(queries[3 * row + role]);
        index->retrieve(query, width, output + static_cast<int64_t>(row) * width, blocked_mask.data(), true);
    }
}
}
