class Request():
    def __init__(self, source, dest, request_size):
        self.source = source
        self.destination = dest
        self.size = request_size
        self.pred = None