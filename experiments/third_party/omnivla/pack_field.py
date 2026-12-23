import sys,json,tarfile,io
from PIL import Image
from pathlib import Path
p=Path(Path('more').read_text().strip())
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
    for name in sys.argv[1:]:
        for src in sorted((p/name).glob('*/trace.jsonl')):
            for f in src.parent.glob('*.json*'):tar.add(f,arcname=str(f.relative_to(p)))
            for r in map(json.loads,src.read_text().splitlines()):
                img=src.parent/r['frame']
                with Image.open(img) as im:
                    im.thumbnail((360,208))
                    b=io.BytesIO();im.save(b,'JPEG',quality=72,optimize=True)
                    info=tarfile.TarInfo(str(img.relative_to(p)));info.size=b.tell();b.seek(0);tar.addfile(info,b)
