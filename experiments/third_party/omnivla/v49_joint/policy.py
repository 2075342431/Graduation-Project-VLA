import math
def instruction(skill,ang):
    if skill=='turn':
        return 'Turn '+('left' if ang<0 else 'right')+' into the orchard lane and stop at the indicated point.'
    if skill=='entry':return 'Enter the orchard lane, recenter and stop at the indicated point.'
    return 'Follow the orchard lane and stop at the indicated point.'

def decode(p):
    speed,w,stop=p['speed'],p['angular'],p['stop']
    if not all(map(math.isfinite,(speed,w,stop))) or stop>=.5 or speed<=.02:
        return 0.,0.
    scale=max(1.,speed/.30,abs(w)/.30)
    return speed/scale,w/scale
