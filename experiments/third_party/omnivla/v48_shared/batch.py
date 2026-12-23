from lane import collect as lanes
from short import collect as primitives
def collect(*args):
    primitives(*args)
    lanes(*args)
