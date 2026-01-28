class Link():
    def __init__(self, from_node, to_node, distance):
        self.from_node = from_node
        self.to_node = to_node
        self.distance = distance
        self.channels = []
        self.spectrum = [0] * 320          # 0 wolny, 1 zajęty
        self.free_slots_number = 320

    def add_channel(self, channel):
        self.channels.append(channel)

        start = channel.slot_number
        width = channel.modulation.slot_number

        for s in range(start, start + width):
            self.spectrum[s] = 1

        self.free_slots_number -= width

    def remove_channel(self, channel):
        self.channels.remove(channel)

        start = channel.slot_number
        width = channel.modulation.slot_number

        for s in range(start, start + width):
            self.spectrum[s] = 0

        self.free_slots_number += width
