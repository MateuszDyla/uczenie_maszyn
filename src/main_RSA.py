import pandas as pd

from topology_elements.Node import Node
from topology_elements.Link import Link
from topology_elements.Route import Route
from topology_elements.Channel import Channel
from topology_elements.Request import Request


def create_nodes(nodes_number):
    nodes = []
    for i in range(nodes_number):
        node = Node(i)
        nodes.append(node)
    return nodes



def init_topology(filepath):
    with open(filepath, 'r') as file:
        nodes_number = int(file.readline())
        links_number = int(file.readline())

        nodes = create_nodes(nodes_number)
        links = []

        line_number = 0
        for line in file:
            array = [int(x) for x in line.split()]
            for i in range (len(array)):
                if array[i]>0:
                    link = Link(nodes[line_number], nodes[i], array[i])
                    nodes[line_number].add_link(link)
                    nodes[line_number].add_connected_node(nodes[i])
                    links.append(link)
            line_number += 1

        if links_number != len(links):
            print("Liczba połączeń się nie zgadza!")

    return nodes, links

def binary_to_link_indices(binary_route):
    link_indices = []
    for i in range(len(binary_route)):
        if binary_route[i] == 1:
            link_indices.append(i)
    return link_indices

def load_routes(filepath, n, k=30):
    routes = [[[] for _ in range(n)] for _ in range(n)]
    with open(filepath, "r") as f:
        total_paths = int(f.readline().strip())
        per_pair = total_paths // (n * (n - 1))  # np. 30

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                for p in range(per_pair):
                    line = f.readline()
                    if not line:
                        raise ValueError("Unexpected EOF while reading .pat file")
                    binary = [int(x) for x in line.split()]

                    if p < k:  # bierzemy tylko pierwsze k
                        routes[i][j].append(binary_to_link_indices(binary))

    return routes





#indeksem jest iteracja
def load_requests(horizon=0):
    df_req = pd.read_csv("../data/test_with_ridge_predictions.csv")[["in_traffic_AVERAGE", "ridge"]]
    real_list = df_req["in_traffic_AVERAGE"].tolist()
    pred_list = df_req["ridge"].tolist()

    requests_arr = []
    requests_iteration = []

    # predykcja jest o parametr horizon wierszy do przodu -> bierzemy pred[t+horizon]
    last_t = len(real_list) - horizon

    for t in range(last_t):
        real_val = real_list[t]
        pred_val = pred_list[t + horizon]

        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if i == j:
                    continue
                req = Request(nodes[i], nodes[j], real_val)  # REAL
                req.pred = pred_val                          # PRED z wyprzedzeniem
                requests_iteration.append(req)


        requests_arr.append(requests_iteration)
        requests_iteration = []

    return requests_arr


SLOT_COUNT = 320

def reset_links():
    for link in links:
        link.channels = []
        link.spectrum = [0] * SLOT_COUNT
        link.free_slots_number = SLOT_COUNT


def first_fit(route_links, width):
    for start in range(0, SLOT_COUNT - width + 1):
        ok = True
        for link in route_links:
            for s in range(start, start + width):
                if link.spectrum[s] == 1:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return start
    return None

def reset_channel_load(channels):
    for ch in channels:
        ch.requests.clear()
        ch.planned_size = 0
        ch.actual_size = 0
        ch.free_space = ch.modulation.max_bitrate

def main_RSA(mode="pred", max_iters=None):
    accepted = 0
    blocked = 0
    overflow = 0
    channels = []

    for it_id, request_iteration in enumerate(request_iterations):
        if max_iters is not None and it_id >= max_iters:
            break
        reset_channel_load(channels)

        for req in request_iteration:
            src_node = req.source
            dest_node = req.destination

            decision_size = req.size
            if mode == "pred":
                decision_size = max(req.size, req.pred)

            served = False
            possible_routes = routes[src_node.name][dest_node.name]

            for route_indices in possible_routes:
                route_links = [links[idx] for idx in route_indices]

                # grooming
                for ch in channels:
                    if ch.links != route_links:
                        continue

                    if ch.planned_size + decision_size <= ch.modulation.max_bitrate:
                        if ch.actual_size + req.size <= ch.modulation.max_bitrate:
                            ch.requests.append(req)
                            ch.planned_size += decision_size
                            ch.actual_size += req.size
                            ch.free_space = ch.modulation.max_bitrate - ch.actual_size
                            accepted += 1
                            served = True
                            break

                if served:
                    break

                # nowy kanał (modulacja dobierana na podstawie decision_size)
                distance = 0
                for l in route_links:
                    distance += l.distance

                ch = Channel(distance, decision_size, slot_number=0, request=req)
                if ch.modulation is None:
                    continue

                # real musi się zmieścić w wybranej modulacji
                if req.size > ch.modulation.max_bitrate:
                    overflow += 1
                    continue

                width = ch.modulation.slot_number
                start = first_fit(route_links, width)
                if start is None:
                    continue

                ch.slot_number = start
                ch.links = route_links

                ch.planned_size = decision_size
                ch.actual_size = req.size
                ch.free_space = ch.modulation.max_bitrate - ch.actual_size

                for l in route_links:
                    l.add_channel(ch)

                channels.append(ch)
                accepted += 1
                served = True
                break

            if not served:
                blocked += 1

        print(f"{mode} ITER {it_id}: accepted={accepted} blocked={blocked} overflow={overflow} channels={len(channels)}")

    return accepted, blocked, overflow, channels


HORIZON = 0
rows = []


nodes, links = init_topology('../data/pol12.net')
request_iterations = load_requests(HORIZON)

for k in [1, 30]:
    print(f"K={k}")
    reset_links()
    routes = load_routes('../data/pol12.pat', len(nodes), k)
    acc_p, blk_p, ov_p, ch_p = main_RSA(mode="pred", max_iters=100000000)

    reset_links()
    acc_r, blk_r, ov_r, ch_r = main_RSA(mode="real", max_iters=100000000)
    rows.append({"k": k, "pred": blk_p, "real": blk_r, "chan_pred": len(ch_p), "chan_real": len(ch_r)})

# print("\n--- SUMMARY ---")
# print("PRED decision -> REAL traffic")
# print("accepted:", acc_p, "blocked:", blk_p, "overflow:", ov_p, "channels:", len(ch_p))
#
# print("\nREAL decision -> REAL traffic (baseline)")
# print("accepted:", acc_r, "blocked:", blk_r, "overflow:", ov_r, "channels:", len(ch_r))

# print("\n--- CHANGE ---")
# print("accepted diff:", acc_p - acc_r)
# print("blocked diff:", blk_p - blk_r)
# print("overflow diff:", ov_p - ov_r)
# print("channels diff:", len(ch_p) - len(ch_r))

df_out = pd.DataFrame(rows).sort_values("k")
out_path = f"blocked_by_k_h{HORIZON}30.csv"
df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
print("Saved:", out_path)
print(df_out.head(20).to_string(index=False))









