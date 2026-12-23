"""Static API checks on existing V8 views, separate from driving results."""
from pathlib import Path
import json
import sys
from v3_policy import decide, MODES

root = Path.home() / '桌面/nav-vla/回放'
folder = root / 'V3三组驾驶架构对照'
folder.mkdir(exist_ok=True)
views = [root/'V8四相机'/f'{name}.png' for name in ('front','left','right','rear')]
memory = root / '多起点记忆与四行验收/field'
records = json.loads((memory/'index.json').read_text())
for mode in sys.argv[1:] or MODES:
    assert mode in MODES
    options = [1,6,8] if mode == 'collaborative' else [6]
    result = decide(mode,'出库绕行',views,memory/records[0]['frame'],
                    {i:memory/records[i]['frame'] for i in options},
                    {'说明':'离线接口测试，四视图与历史图可能在不同位置，车未启动。'})
    print(mode,result,flush=True)
    (folder/f'{mode}_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))

