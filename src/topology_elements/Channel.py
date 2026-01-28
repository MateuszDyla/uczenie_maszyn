from .Modulation import Modulation

class Channel:

    mod_QPSK = Modulation("QPSK", float('inf') , 200, 6)
    mod_8QAM = Modulation("8QAM", float('inf') , 400, 9)
    mod_16QAM1 = Modulation("16QAM", 800, 400, 6)
    mod_16QAM2 = Modulation("16QAM", 1600, 600, 9)
    mod_32QAM = Modulation("32QAM", 200, 800, 9)
    mod_dict = {
        "QPSK": mod_QPSK,
        "8QAM": mod_8QAM,
        "16QAM1": mod_16QAM1,
        "16QAM2": mod_16QAM2,
        "32QAM": mod_32QAM
    }

    def select_modulation(self, distance, request_size):
        copy_dict = self.mod_dict.copy()

        # filtr: zasięg + minimalny bitrate
        for k in list(copy_dict.keys()):
            if distance > copy_dict[k].max_distance or request_size > copy_dict[k].max_bitrate:
                del copy_dict[k]

        # wybór najlepszego trybu - najmniej slotów lub max bitrate jesli remis - do groomingu:
        # 1) min slots
        # 2) remis -> max bitrate (grooming)
        best = None

        for m in copy_dict.values():
            if best is None:
                best = m
                continue

            if m.slot_number < best.slot_number:
                best = m
            elif m.slot_number == best.slot_number and m.max_bitrate > best.max_bitrate:
                best = m

        return best


    #channel musi byc wybrany na podstawie dystansow miedzy wszystkimi wezlami :) :(
    #z tego powodu self.links
    def __init__(self, distance, request_size, slot_number=0, request=None):
        self.distance = distance
        self.request_size = request_size
        self.modulation = self.select_modulation(distance, request_size)
        self.slot_number = slot_number

        self.requests = []
        self.links = []
        if request is not None:
            self.requests.append(request)

        self.free_space = 0
        if self.modulation is not None:
            self.free_space = self.modulation.max_bitrate - request_size


    def groom_request(self, request):
        self.requests.append(request)
        self.request_size += request.size
        self.free_space -= request.size
