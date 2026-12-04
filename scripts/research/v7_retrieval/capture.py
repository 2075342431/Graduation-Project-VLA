"""在隔离 ROS 域采集完整、独立的检索校准与测试短回合。"""

import argparse
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
from collect_episodes import image_to_bgr, jpeg_encode, stamp_s, yaw_from_quat
from episode_start import EpisodeStart

SPEC = ROOT / "configs/tasks/research/v7_a_memory_retrieval_v1.json"


class Recorder(Node):
    def __init__(self,scene):
        super().__init__("v7_retrieval_holdout")
        self.scene=scene
        self.odom=self.physics=self.buffer=None
        self.command=self.create_publisher(Twist,"/cmd_vel",10)
        self.create_subscription(Odometry,"/odom",self.receive_odom,30)
        self.create_subscription(Image,"/camera/color/image_raw",self.receive_image,qos_profile_sensor_data)
        self.create_subscription(String,"/agri/physics",self.receive_physics,15)
        self.confirm=EpisodeStart(self)

    def receive_odom(self,message):
        pose=message.pose.pose
        self.odom=(stamp_s(message),pose.position.x,pose.position.y,yaw_from_quat(pose.orientation),
                   message.twist.twist.linear.x,message.twist.twist.angular.z)

    def receive_image(self,message):
        stamp=stamp_s(message)
        if self.buffer is not None and self.odom and abs(stamp-self.odom[0])<=0.13:
            self.buffer.append((stamp,self.odom[1:4],jpeg_encode(image_to_bgr(message),85)))

    def receive_physics(self,message):
        report=json.loads(message.data)
        if report["scene_id"]==self.scene:
            self.physics=(report["stamp"],report["obstacle_contacts"])

    def spin_until(self,pred,timeout_sim,wall_guard=20):
        started=self.odom[0] if self.odom else None
        deadline=time.monotonic()+wall_guard
        while rclpy.ok() and time.monotonic()<deadline:
            rclpy.spin_once(self,timeout_sec=0.04)
            if pred():
                return True
            if started is not None and self.odom[0]-started>=timeout_sim:
                break
        return False

    def capture(self,clip):
        reason=self.confirm.confirm({"scene_id":self.scene},clip["spawn"],lambda:self.odom)
        if reason:
            return [],{"status":reason}
        if not self.spin_until(lambda:self.physics is not None and abs(self.physics[0]-self.odom[0])<=0.20,
                               2.0,wall_guard=12):
            return [],{"status":"no_physics"}
        before=self.physics[1]
        start=self.odom
        self.buffer=[]
        current=float("-inf")
        message=Twist()
        message.linear.x=0.28

        def finished():
            nonlocal current
            now=self.odom[0]
            if self.physics[1]>before or now-start[0]>=2.6:
                return True
            if now-current>=0.08:
                self.command.publish(message)
                current=now
            return False

        try:
            complete=self.spin_until(finished,3.0,wall_guard=25)
        finally:
            self.command.publish(Twist())
            self.spin_until(lambda:False,0.85,wall_guard=10)
        hits=self.physics[1]-before
        frames,self.buffer=self.buffer,None
        displacement=float(np.linalg.norm(np.asarray(self.odom[1:3])-start[1:3]))
        success=complete and not hits and len(frames)>=4 and displacement>=0.40
        return frames,{"status":"succeeded" if success else "capture_failed",
                       "obstacle_contacts":hits,"frames":len(frames),
                       "displacement_m":displacement,"start_time_s":start[0]}


def save(path, frames, scene, records):
    temp=path.with_suffix(".h5.partial")
    with h5py.File(temp,"x") as archive:
        archive.attrs["scene_id"]=scene
        archive.attrs["pose_frame"]="sim-world odometry, aligned to the reference map with a fixed start transform"
        archive.attrs["episodes_json"]=json.dumps(records,ensure_ascii=False)
        archive.create_dataset("time_s",data=[frame[0] for frame in frames])
        archive.create_dataset("xy_yaw",data=[frame[1] for frame in frames])
        rgb=archive.create_dataset("rgb_jpeg",(len(frames),),dtype=h5py.vlen_dtype(np.dtype("uint8")))
        for i,(_,_,image) in enumerate(frames):
            rgb[i]=image
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--clip",action="append")
    args=parser.parse_args()
    spec=json.loads(SPEC.read_text(encoding="utf-8"))
    scene=json.loads((ROOT/spec["scene_dir"]/"metadata.json").read_text(encoding="utf-8"))
    assert scene["scene_id"]==spec["scene_id"]
    clips=spec["clips"]
    if args.clip:
        clips=[clip for clip in clips if clip["id"] in args.clip]
        if len(clips)!=len(set(args.clip)):
            raise ValueError("指定了未知回合")
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/"holdout.h5"
    if path.exists():
        raise FileExistsError(path)
    rclpy.init()
    node=Recorder(scene["scene_id"])
    frames,records=[],[]
    try:
        if not node.spin_until(lambda:node.odom is not None,5.0,wall_guard=35):
            raise RuntimeError("未收到桥接里程计")
        for clip in clips:
            first=len(frames)
            data,stats=node.capture(clip)
            frames.extend(data)
            entry={**clip,**stats,"begin":first,"end":len(frames)}
            records.append(entry)
            print(json.dumps(entry,ensure_ascii=False),flush=True)
    finally:
        node.command.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()
        if frames:
            save(path,frames,scene["scene_id"],records)
        (args.out/"holdout_summary.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return 0 if records and all(e["status"]=="succeeded" for e in records) else 1


if __name__=="__main__":
    raise SystemExit(main())
