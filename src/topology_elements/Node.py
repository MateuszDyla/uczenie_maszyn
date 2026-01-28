class Node:
    def __init__(self, name):
        self.name = name
        self.connected_nodes = []   # lista Node
        self.links = []             # lista Link
        self.is_active = True
        self.routes_to = {}         # dict[dest_name or dest_node] -> list[route]

    def add_route(self, route, dest_node):
        # możesz kluczować po obiekcie dest_node albo po nazwie dest_node.name
        key = dest_node  # albo: key = dest_node.name
        self.routes_to.setdefault(key, []).append(route)

    def add_connected_node(self, node):
        if node not in self.connected_nodes:
            self.connected_nodes.append(node)

    def add_link(self, link):
        self.links.append(link)
