import torch
from torch import nn
from layers.DMSFTransformer import DMSFTransformer
from layers.Other import FourierLayer, SparseDispatcher, series_decomp_multi
from layers.Layer import Transformer_Layer

class Network(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len, stride, padding_patch, channel):
        super(Network, self).__init__()

        # 防止维度过大占用空间
        self.pred_len = pred_len
        self.begin_transf = channel > 21
        if channel > 21:
            self.down_channel = nn.Sequential(
                nn.Linear(channel, channel // 2),
                nn.BatchNorm1d(seq_len),
                nn.GELU(),
                nn.Linear(channel // 2, 21),
                nn.BatchNorm1d(seq_len),
            )
            self.up_channel = nn.Sequential(
                nn.Linear(21, channel)
            )
            channel = 21

        # Non-linear Stream
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch
        self.dim = patch_len * patch_len
        self.patch_num = (seq_len - patch_len)//stride + 1
        if padding_patch == 'end': # can be modified to general case
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride)) 
            self.patch_num += 1

        # Patch Embedding
        self.fc1 = nn.Linear(patch_len, self.dim)
        self.gelu1 = nn.GELU()
        self.bn1 = nn.BatchNorm1d(self.patch_num)
        
        # CNN Depthwise
        self.conv1 = nn.Conv1d(self.patch_num, self.patch_num,
                               patch_len, patch_len, groups=self.patch_num)
        self.gelu2 = nn.GELU()
        self.bn2 = nn.BatchNorm1d(self.patch_num)

        # Residual Stream
        self.fc2 = nn.Linear(self.dim, patch_len)

        # CNN Pointwise
        self.conv2 = nn.Conv1d(self.patch_num, self.patch_num, 1, 1)
        self.gelu3 = nn.GELU()
        self.bn3 = nn.BatchNorm1d(self.patch_num)

        # Flatten Head
        self.flatten1 = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(self.patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)

        # Linear Stream
        # MLP
        self.fc5 = nn.Linear(seq_len, pred_len * 4)
        self.avgpool1 = nn.AvgPool1d(kernel_size=2)
        self.ln1 = nn.LayerNorm(pred_len * 2)

        self.fc6 = nn.Linear(pred_len * 2, pred_len)
        self.avgpool2 = nn.AvgPool1d(kernel_size=2)
        self.ln2 = nn.LayerNorm(pred_len // 2)

        self.fc7 = nn.Linear(pred_len // 2, pred_len)

        # Streams Concatination
        self.fc8 = nn.Linear(pred_len * 3, pred_len)

        # tri
        n_heads = 1
        for i in range(1,channel+1):
            if channel % i == 0 and i <= 16:
                n_heads = i
        # self.transformer = DMSFTransformer(d_model=channel,n_heads=n_heads,seq_len=seq_len)
        self.proj_out = nn.Linear(seq_len, pred_len)
        patch_size = []
        for i in range(seq_len//2+1, 1, -1):
            if seq_len % i == 0 and len(patch_size) < 4:
                patch_size.append(i)
        assert (len(patch_size) == 4)
        self.experts = nn.ModuleList()
        for patch in patch_size:
            patch_nums = int(seq_len / patch)
            self.experts.append(Transformer_Layer(device='cuda', d_model=1, d_ff=32,
                                      dynamic=False, num_nodes=channel, patch_nums=patch_nums,
                                      patch_size=patch, factorized=True, layer_number=1, batch_norm=False))
        self.up_proj = nn.Linear(1, 4)
        self.seasonality_model = FourierLayer(pred_len=0, k=3)
        self.trend_model = series_decomp_multi(kernel_size=[4, 8, 12])
        self.w_noise = nn.Linear(seq_len, 4)
        self.w_gate = nn.Linear(seq_len, 4)
        self.start_linear = nn.Linear(in_features=channel, out_features=1)
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        #=================new_x===================
        self.new_x_fc5 = nn.Linear(seq_len, pred_len * 4)
        self.new_x_avgpool1 = nn.AvgPool1d(kernel_size=2)
        self.new_x_ln1 = nn.LayerNorm(pred_len * 2)

        self.new_x_fc6 = nn.Linear(pred_len * 2, pred_len)
        self.new_x_avgpool2 = nn.AvgPool1d(kernel_size=2)
        self.new_x_ln2 = nn.LayerNorm(pred_len // 2)

        self.new_x_fc7 = nn.Linear(pred_len // 2, pred_len)

        self.k = 4
        
    def cv_squared(self, x):
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def _gates_to_load(self, gates):
        return (gates > 0).sum(0)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()

        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.k
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)
        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_out), 1)
        normal = Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)
        prob = torch.where(is_in, prob_if_in, prob_if_out)
        return prob

    def seasonality_and_trend_decompose(self, x):
        ans = []
        for idx in range(x.shape[-1]):
            tmpx = x[:, :, :, idx]
            _, trend = self.trend_model(tmpx)
            seasonality, _ = self.seasonality_model(tmpx)
            ans.append((tmpx + seasonality + trend).unsqueeze(-1))
        return torch.cat(ans,dim=-1).mean(dim=-1)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        x = self.start_linear(x).squeeze(-1)

        # clean_logits = x @ self.w_gate
        clean_logits = self.w_gate(x)
        if train:
            # raw_noise_stddev = x @ self.w_noise
            raw_noise_stddev = self.w_noise(x)
            noise_stddev = ((self.softplus(raw_noise_stddev) + noise_epsilon))
            noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits
        # calculate topk + 1 that will be needed for the noisy gates
        top_logits, top_indices = logits.topk(min(self.k + 1, 4), dim=1)

        top_k_logits = top_logits[:, :self.k]
        top_k_indices = top_indices[:, :self.k]
        top_k_gates = self.softmax(top_k_logits)

        zeros = torch.zeros_like(logits, requires_grad=True)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)

        if self.k < 4 and train:
            load = (self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits)).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load

    def forward(self, s, t, x):
        # x: [Batch, Input, Channel]
        # s - seasonality
        # t - trend
        
        # new_x = self.transformer(x) + x
        # new_x = new_x / 2
        # new_x = new_x.permute(0, 2, 1)
        # new_x = self.proj_out(new_x)
        # new_x = new_x.permute(0, 2, 1)
        if self.begin_transf:
            x = self.down_channel(x)
        new_x = self.up_proj(x.unsqueeze(-1)) # [bs, input, channel, 4]
        new_x = self.seasonality_and_trend_decompose(new_x) # [bs, input, channel]
        gates, load = self.noisy_top_k_gating(new_x, self.training)
        importance = gates.sum(0)
        balance_loss = self.cv_squared(importance) + self.cv_squared(load)
        dispatcher = SparseDispatcher(4, gates)
        expert_inputs = dispatcher.dispatch((0.1 * x + 0.9 * new_x).unsqueeze(-1))
        expert_outputs = [
            self.experts[i](expert_inputs[i])[0] for i in range(len(self.experts))
        ]
        output = dispatcher.combine(expert_outputs).squeeze(-1) # [Batch, Input, Channel]
        new_x = self.up_channel(output) if self.begin_transf else output
        # --------------------------------------

        s = s.permute(0,2,1) # to [Batch, Channel, Input]
        t = t.permute(0,2,1) # to [Batch, Channel, Input]
        new_x = new_x.permute(0,2,1) # to [Batch, Channel, Input]
        
        # Channel split for channel independence
        B = s.shape[0] # Batch size
        C = s.shape[1] # Channel size
        I = s.shape[2] # Input size
        s = torch.reshape(s, (B*C, I)) # [Batch and Channel, Input]
        t = torch.reshape(t, (B*C, I)) # [Batch and Channel, Input]
        new_x = torch.reshape(new_x, (B*C, I)) # [Batch and Channel, Input]

        # Non-linear Stream
        # Patching
        if self.padding_patch == 'end':
            s = self.padding_patch_layer(s)
        s = s.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # s: [Batch and Channel, Patch_num, Patch_len]
        
        # Patch Embedding
        s = self.fc1(s)
        s = self.gelu1(s)
        s = self.bn1(s)

        res = s

        # CNN Depthwise
        s = self.conv1(s)
        s = self.gelu2(s)
        s = self.bn2(s)

        # Residual Stream
        res = self.fc2(res)
        s = s + res

        # CNN Pointwise
        s = self.conv2(s)
        s = self.gelu3(s)
        s = self.bn3(s)

        # Flatten Head
        s = self.flatten1(s)
        s = self.fc3(s)
        s = self.gelu4(s)
        s = self.fc4(s)

        # Linear Stream
        # MLP
        t = self.fc5(t)
        t = self.avgpool1(t)
        t = self.ln1(t)

        t = self.fc6(t)
        t = self.avgpool2(t)
        t = self.ln2(t)

        t = self.fc7(t)
        # new_x
        new_x = self.new_x_fc5(new_x)
        new_x = self.new_x_avgpool1(new_x)
        new_x = self.new_x_ln1(new_x)
        new_x = self.new_x_fc6(new_x)
        new_x = self.new_x_avgpool2(new_x)
        new_x = self.new_x_ln2(new_x)
        new_x = self.new_x_fc7(new_x)

        # Streams Concatination
        x = torch.cat((s, t, new_x), dim=1)
        x = self.fc8(x)

        # Channel concatination
        x = torch.reshape(x, (B, C, self.pred_len)) # [Batch, Channel, Output]

        x = x.permute(0,2,1) # to [Batch, Output, Channel]

        return x, balance_loss