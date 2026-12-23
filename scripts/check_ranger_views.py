"""读取同一 ROS 仿真时间戳的四路 RGB 和标定，不控制车辆。"""
from pathlib import Path
import sys
import time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from PIL import Image as Picture

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
rclpy.init()
node = rclpy.create_node("check_ranger_views")
frames = {}
names = ("front","left","right","rear")

def receive(key, msg):
    t = msg.header.stamp
    if t.sec < 3:
        return
    frames.setdefault((t.sec,t.nanosec),{})[key] = msg
    if len(frames)>12:
        del frames[min(frames)]

for name in names:
    base = "/camera/" + ("" if name=="front" else name+"/") + "color/"
    for topic, kind in (("image_raw",Image),("camera_info",CameraInfo)):
        node.create_subscription(kind,base+topic,lambda m,k=(name,topic):receive(k,m),qos_profile_sensor_data)
end = time.monotonic()+160
while time.monotonic()<end:
    rclpy.spin_once(node,timeout_sec=.3)
    done = [k for k,v in frames.items() if len(v)==8]
    if done:
        t=max(done)
        data=frames[t]
        for name in names:
            im=data[name,"image_raw"]
            ci=data[name,"camera_info"]
            assert im.header.frame_id==ci.header.frame_id and im.encoding=="rgb8"
            assert (im.width,im.height)==(ci.width,ci.height)
            Picture.frombytes("RGB",(im.width,im.height),bytes(im.data)).save(out/(name+".png"))
            print(t,name,ci.header.frame_id,im.width,im.height,ci.k[0])
        break
else:
    raise RuntimeError("no synchronized frames")
node.destroy_node()
rclpy.shutdown()
