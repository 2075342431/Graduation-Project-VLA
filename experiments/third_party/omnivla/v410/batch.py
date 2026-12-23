import os
def collect(*args):
 if os.environ['L']=='G':
    import expert
    return expert.collect(*args)
 import lane,short
 short.collect(*args)
 lane.collect(*args)
