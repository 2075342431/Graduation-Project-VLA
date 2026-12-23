"""Serve the frozen visual index, loading OmniVLA only for A and C."""
import json
import os
import socket
from pathlib import Path


def infer(frame, goal):
    with socket.socket(socket.AF_UNIX) as pipe:
        pipe.settimeout(30)
        pipe.connect(os.environ['V3_SOCKET'])
        request = dict(frame=str(frame),target=str(goal))
        pipe.sendall((json.dumps(request)+'\n').encode())
        return json.loads(pipe.makefile('rb').readline())


def serve():
    from features import distance
    use_vla = os.environ['V3_MODE'] != 'pure_vlm'
    if use_vla:
        import torch
        # Reuse the same image-only inference setup without the legacy daemon.
        import cloud_server
        path = Path(Path('turnout').read_text().strip())/'chosen.pt'
        cloud_server.mods.load_state_dict(torch.load(path,weights_only=True))
    with socket.socket(socket.AF_UNIX) as server:
        path = os.environ['V3_SOCKET']
        server.bind(path)
        os.chmod(path,0o600)
        server.listen()
        print('V3_READY',flush=True)
        while True:
            client,_ = server.accept()
            with client:
                try:
                    request = json.loads(client.makefile('rb').readline())
                    if 'localize' in request:
                        result = dict(dist=distance(request['localize']).tolist())
                    elif use_vla:
                        result = cloud_server.predict(request['frame'],request['target'])
                    else:
                        raise ValueError('Pure VLM has no trajectory service')
                    client.sendall((json.dumps(result)+'\n').encode())
                except Exception as exc:
                    print(type(exc).__name__,flush=True)


if __name__ == '__main__':
    serve()
