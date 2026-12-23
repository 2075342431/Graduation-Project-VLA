"""Ranger 额外 RGB 相机。车体系 x 前 y 左 z 上，四元数 xyzw。"""
import copy
import math


def mounts(front_pos, front_rot):
    x, y, z, w = front_rot
    for name, angle, pos in (
        ("left", 90, (0., .22, front_pos[2])),
        ("right", -90, (0., -.22, front_pos[2])),
        ("rear", 180, (-front_pos[0], 0., front_pos[2])),
    ):
        a = math.radians(angle) / 2
        c, s = math.cos(a), math.sin(a)
        yield name, pos, (c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z)


def configure(cfg):
    front = cfg.camera
    for name, pos, rot in mounts(front.offset.pos, front.offset.rot):
        cam = copy.deepcopy(front)
        cam.prim_path = front.prim_path.rsplit("/", 1)[0] + "/" + name + "_cam"
        cam.data_types = ["rgb"]
        cam.offset.pos, cam.offset.rot = pos, rot
        setattr(cfg, "camera_" + name, cam)


class Surround:
    def __init__(self, scene, device, front_pos, front_rot):
        import torch
        self.views = {}
        for name, pos, rot in mounts(front_pos, front_rot):
            self.views[name] = (scene["camera_"+name], torch.tensor(pos, device=device),
                                torch.tensor(rot, device=device), pos, rot)

    def follow(self, pose):
        from isaaclab.utils.math import quat_apply, quat_mul
        for cam, offset, rot, _, _ in self.views.values():
            pos = pose[:3] + quat_apply(pose[3:7], offset)
            cam.set_world_poses(pos[None], quat_mul(pose[3:7], rot)[None], convention="ros")

    def attach(self, node, tf, tf_msg, base, image_type, info_type, qos, info_qos):
        self.pubs = {}
        for name, (cam, _, _, pos, rot) in self.views.items():
            frame = "camera_" + name + "_optical_frame"
            prefix = "/camera/" + name + "/color/"
            tf.transforms.append(tf_msg(base, frame, pos, rot, 0.))
            self.pubs[name] = (frame, node.create_publisher(image_type, prefix+"image_raw", qos),
                               node.create_publisher(info_type, prefix+"camera_info", info_qos))

    def publish(self, stamp, image_type, cam_info):
        for name, (cam, *_) in self.views.items():
            frame, images, infos = self.pubs[name]
            rgb = cam.data.output["rgb"].torch[0, :, :, :3].contiguous().cpu().numpy()
            info = cam_info(frame, stamp)
            msg = image_type()
            msg.header = info.header
            msg.height, msg.width = rgb.shape[:2]
            msg.encoding = "rgb8"
            msg.step = msg.width * 3
            msg.data = rgb.tobytes()
            images.publish(msg)
            infos.publish(info)
