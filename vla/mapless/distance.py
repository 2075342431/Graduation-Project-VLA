"""单一跟行技能的语言距离探针，输入整句 UTF-8 字节。"""
import torch
from torch import nn


class DistanceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(257, 24, padding_idx=256)
        self.read = nn.Linear(24, 2)

    def forward(self, phrases):
        tokens = nn.utils.rnn.pad_sequence(
            [torch.tensor(list(s.encode()), device=self.emb.weight.device) for s in phrases],
            batch_first=True, padding_value=256)
        weight, value = self.read(self.emb(tokens)).unbind(-1)
        attention = weight.masked_fill(tokens == 256, -torch.inf).softmax(-1)
        return (attention * value).sum(-1)


def instruction(i, distance):
    return ('请沿当前行前进{}米并停车。' if i == 0 else
            'Follow this lane for {} meters and come to a stop.').format(distance)


if __name__ == '__main__':
    torch.manual_seed(51)
    head = DistanceHead()
    opt = torch.optim.AdamW(head.parameters(), lr=.035)
    templates = ['向前行驶{}米后停下', '沿行开{}米停车', '请前进{}米。',
                 'Drive {} meters and stop.', 'Go forward {} m.', 'Follow the lane for {} meters.']
    pairs = [(t.format(n), n) for t in templates for n in range(1, 8)]
    words, y = zip(*pairs)
    for _ in range(500):
        loss = (head(words)-torch.tensor(y)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print('训练误差',loss.item())
    print('新模板',head([instruction(i,n) for i in range(2) for n in (2,4,6)]))
    torch.save(head.state_dict(), 'distance.pt')
