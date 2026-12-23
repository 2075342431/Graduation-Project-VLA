"""任务级递推记忆。临时技能切换不重置 hidden。"""
import torch
from torch import nn


class MissionPolicy(nn.Module):
    events = ('continue', 'subgoal', 'deviation', 'stop_mismatch')
    plans = ('follow', 'enter', 'search', 'stop', 'recover', 'report_missing')

    def __init__(self, observation_dim, hidden=64):
        super().__init__()
        self.words = nn.Embedding(256, 32)
        self.language = nn.GRU(32, 32, batch_first=True)
        self.focus = nn.Linear(32, 1)
        self.memory = nn.GRU(observation_dim + 32, hidden, batch_first=True)
        self.event = nn.Linear(hidden, len(self.events))
        self.next_plan = nn.Linear(hidden, len(self.plans))
        self.progress = nn.Linear(hidden, 4)

    def encode(self, phrases):
        seq = [torch.tensor(list(s.encode()), device=self.words.weight.device) for s in phrases]
        packed = nn.utils.rnn.pack_sequence([self.words(x) for x in seq], enforce_sorted=False)
        encoded,_ = self.language(packed)
        features, lengths = nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True)
        valid = torch.arange(features.size(1),device=features.device)[None] < lengths[:,None].to(features.device)
        weights = self.focus(features).squeeze(-1).masked_fill(~valid,-torch.inf).softmax(-1)
        return (features * weights.unsqueeze(-1)).sum(1)

    def forward(self, observations, text, hidden=None):
        context = text[:,None].expand(-1, observations.size(1), -1)
        z, hidden = self.memory(torch.cat((observations, context), -1), hidden)
        return dict(event=self.event(z), plan=self.next_plan(z), progress=self.progress(z)), hidden
