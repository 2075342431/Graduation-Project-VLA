"""Transfer completed runs with all four views. Original images stay on act."""
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from PIL import Image

base = Path(sys.argv[1])
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
    tar.add(base/'frozen.sha256',arcname='frozen.sha256')
    for mode in sys.argv[2:]:
        folder = base/mode
        rows = [json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines()]
        if rows[-1]['status']=='running' and not os.environ.get('V3_PREVIEW'):
            raise RuntimeError('incomplete')
        for row in rows[int(os.environ.get('V3_SKIP_FRAMES','0')):]:
            for filename in row['views']:
                with Image.open(folder/filename) as im:
                    im.thumbnail((384,216))
                    stream = io.BytesIO()
                    im.save(stream,'JPEG',quality=76,optimize=True)
                    info = tarfile.TarInfo(mode+'/'+filename)
                    info.size = stream.tell()
                    stream.seek(0)
                    tar.addfile(info,stream)
        tar.add(folder/'start.json',arcname=mode+'/start.json')
        trace = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
        info = tarfile.TarInfo(mode+'/trace.jsonl')
        info.size = len(trace)
        tar.addfile(info,io.BytesIO(trace))
