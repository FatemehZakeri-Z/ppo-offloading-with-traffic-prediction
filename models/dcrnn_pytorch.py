# E:\PPO-new\models\dcrnn_pytorch.py
import torch
import torch.nn as nn
import numpy as np

def calculate_scaled_laplacian(adj_mx):
    n = adj_mx.shape[0]
    A = adj_mx
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    lambda_max = np.linalg.eigvals(L).real.max()
    return (2 * L / lambda_max) - np.eye(n)

def cheb_polynomial(L_tilde, K):
    N = L_tilde.shape[0]
    T_k = [np.eye(N, dtype=np.float32)]
    if K > 1:
        T_k.append(L_tilde.astype(np.float32))
    for k in range(2, K):
        T_k.append(2 * L_tilde @ T_k[-1] - T_k[-2])
    return T_k

class DCGRUCell(nn.Module):
    """
    وزن‌ها روی محور feature هستند و بین تمام نودها share می‌شوند.
    هیچ flattenای روی محور نود انجام نمی‌دهیم.
    """
    def __init__(self, num_nodes, input_dim, hidden_dim, cheb_K, cheb_polys):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.cheb_K = cheb_K

        # Chebyshev bases -> buffer [K, N, N]
        self.register_buffer(
            'cheb_polys',
            torch.stack([torch.tensor(C, dtype=torch.float32) for C in cheb_polys], dim=0)
        )

        in_x = input_dim * cheb_K
        in_h = hidden_dim * cheb_K
        fused = in_x + in_h

        # اعمال روی بُعد feature به‌صورت shared برای همه نودها
        self.lin_gate = nn.Linear(fused, 2 * hidden_dim)
        self.lin_cand = nn.Linear(fused, hidden_dim)

    def graph_conv_concat(self, x):
        """
        x: [B, N, C]  -> خروجی: [B, N, K*C]
        هر پایه‌ی چبیشف: [N,N] @ [B,N,C] -> [B,N,C]
        """
        B, N, C = x.shape
        outs = []
        for k in range(self.cheb_K):
            Lk = self.cheb_polys[k]           # [N, N]
            xk = torch.einsum('nm,bmc->bnc', Lk, x)
            outs.append(xk)
        return torch.cat(outs, dim=-1)        # [B, N, K*C]

    def forward(self, x_t, h_prev):
        """
        x_t:   [B, N, input_dim]
        h_prev:[B, N, hidden_dim]
        h_t:   [B, N, hidden_dim]
        """
        # Graph conv روی ورودی و وضعیت قبلی
        x_gc = self.graph_conv_concat(x_t)  # [B, N, K*input_dim]
        h_gc = self.graph_conv_concat(h_prev)  # [B, N, K*hidden_dim]

        # گیت‌ها از ترکیب x_gc و h_gc
        z = torch.cat([x_gc, h_gc], dim=-1)  # [B, N, fused]
        B, N, F = z.shape
        z2 = z.reshape(B * N, F)
        gates = torch.sigmoid(self.lin_gate(z2)).reshape(B, N, 2 * self.hidden_dim)
        z_gate, r_gate = torch.chunk(gates, 2, dim=-1)  # هرکدام [B,N,hidden]

        # 🔧 اصلاح: r را روی h_prev می‌زنیم، بعد graph conv می‌گیریم
        h_prev_r = h_prev * r_gate  # [B,N,hidden]
        h_gc_r = self.graph_conv_concat(h_prev_r)  # [B,N,K*hidden]

        # کاندید
        zc = torch.cat([x_gc, h_gc_r], dim=-1)  # [B,N,fused]
        zc2 = zc.reshape(B * N, zc.shape[-1])
        h_tilde = torch.tanh(self.lin_cand(zc2)).reshape(B, N, self.hidden_dim)

        # آپدیت نهایی
        h_t = (1 - z_gate) * h_prev + z_gate * h_tilde
        return h_t


class DCRNN(nn.Module):
    def __init__(self, adj_mx, num_nodes, input_dim=1, hidden_dim=64, cheb_K=3, horizon=1):
        super().__init__()
        L_tilde = calculate_scaled_laplacian(adj_mx)
        cheb_polys = cheb_polynomial(L_tilde, cheb_K)
        self.cell = DCGRUCell(num_nodes, input_dim, hidden_dim, cheb_K, cheb_polys)
        self.proj = nn.Linear(hidden_dim, 1)  # per-node projection
        self.horizon = horizon
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

    def forward(self, x):
        """
        x: [B, T, N, 1] -> y: [B, 1, N, 1]
        """
        B, T, N, _ = x.shape
        h = torch.zeros(B, N, self.hidden_dim, device=x.device)
        for t in range(T):
            h = self.cell(x[:, t, :, :], h)    # x_t: [B,N,1]
        y = self.proj(h).unsqueeze(1)          # [B,1,N,1]
        return y
