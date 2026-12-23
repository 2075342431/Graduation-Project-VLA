import sys,types,pathlib
from pathlib import Path
root=Path(__file__).resolve().parent
up=root.parents[1]/'third_party/OmniVLA'
sys.path.insert(0,str(up))
for m in ['prismatic','prismatic.models','prismatic.training','prismatic.models.backbones','prismatic.models.backbones.llm','prismatic.vla','prismatic.extern','prismatic.extern.hf']:
    mod=types.ModuleType(m)
    mod.__path__=[str(up.joinpath(*m.split('.')))]
    sys.modules[m]=mod
from inference import run_omnivla as r
print('imports ok',r.torch.__version__)
from transformers import AutoTokenizer
class LocalProcessor:
    @staticmethod
    def from_pretrained(path,**kwargs):
        return r.PrismaticProcessor(r.PrismaticImageProcessor.from_pretrained(path),AutoTokenizer.from_pretrained(path))
    register=r.AutoProcessor.register
r.AutoProcessor=LocalProcessor
