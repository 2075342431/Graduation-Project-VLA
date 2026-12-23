import os
def collect(*args):
 if os.environ['L']=='C':
    from short import collect as primitives
    from lane import collect as lanes
    primitives(*args)
    lanes(*args)
 else:
    import expert
    expert.collect(*args)
