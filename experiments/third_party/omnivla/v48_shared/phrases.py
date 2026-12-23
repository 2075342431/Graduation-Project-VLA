import json
train=[]
for zh,en in [
(['左转九十度','向左转一个直角','向左转90度','左转','往左转弯'],['turn left','make a left turn','turn left 90 degrees','steer left','take a left']),
(['右转九十度','向右转一个直角','向右转90度','右转','往右转弯'],['turn right','make a right turn','turn right 90 degrees','steer right','take a right']),
(['直行一点五米','向前行驶1.5米','直走一米半','往前开一米半','前进1.5米'],['drive straight for 1.5 meters','go forward one and a half meters','move straight ahead 1.5 m','advance 1.5 meters','go straight for 1.5 m']),
(['立即停车','马上停下','停止行驶','刹车','现在停车'],['stop now','brake immediately','come to a stop','stop here','halt'])]:
 train.append([p+s+e for p,e in [('',''),('请','。'),('现在请','并保持静止。')] for s in zh]+[p+s+e for p,e in [('',''),('Please ','.'),('Now ', ' and stay stopped.')] for s in en])
val=['执行左转动作','执行右转动作','向前直开一米半','请马上制动停车']
test=[['麻烦向左转九十度后停下','麻烦向右转九十度后停下','麻烦沿直线前进一米半后停车','马上刹车并停住'],
['Make a 90 degree left turn and stop.','Make a 90 degree right turn and stop.','Drive forward 1.5 meters then stop.','Bring the vehicle to a halt now.'],
['往左拐一个直角然后停车','往右拐一个直角然后停车','往正前方开1.5米后停住','立刻停止前进'],
['Please take a left and stop there.','Please take a right and stop there.','Continue straight for one and a half meters and stop.','Apply the brakes right away.']]
assert not set(sum(test,[]))&set(sum(train,[]))
if __name__=='__main__':json.dump(dict(train=train,val=val,test=test),open('instructions.json','w'),ensure_ascii=False,indent=1)
