import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.runtime import compute_grad
from physika.runtime import _physika_index
from physika.runtime import _loop_range
from physika.runtime import _set_field

# === Functions ===
def empty_graph(n_vertices):
    z = torch.stack([torch.stack([((a + b) * 0.0) for _fi_b, b in _loop_range(0, int(n_vertices))]) for _fi_a, a in _loop_range(0, int(n_vertices))])
    g = UndirectedGraph()
    g.adjacency = _set_field(g.adjacency, z)
    return g

# === Classes ===
class UndirectedGraph(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.adjacency = None

    def num_vertices(self):
        this = self
        n = int(self.adjacency.shape[0])
        return n

    def has_edge(self, u, v):
        this = self
        m = self.adjacency
        r = m[_physika_index(u)]
        return r[_physika_index(v)]

    def degree(self, u):
        this = self
        u = torch.as_tensor(u, device=DEVICE).to(torch.get_default_dtype())
        m = self.adjacency
        r = m[_physika_index(u)]
        return torch.sum(_math_tensor(r))

    def sq_degree_sum(self, s):
        this = self
        n = int(self.adjacency.shape[0])
        s = torch.as_tensor(s, device=DEVICE).to(torch.get_default_dtype())
        m = self.adjacency
        acc = 0
        for i in range(int(0), int(n)):
            d = 0
            for j in range(int(0), int(n)):
                d = d + (s * m[int(i), int(j)])
            acc = acc + (d * d)
        return acc

    def neighbors(self, u):
        this = self
        m = self.adjacency
        return m[_physika_index(u)]

    def add_weighted_edge(self, u, v, w):
        this = self
        n = int(self.adjacency.shape[0])
        w = torch.as_tensor(w, device=DEVICE).to(torch.get_default_dtype())
        m = self.adjacency
        new_adj = torch.stack([torch.stack([m[int(_fi_a), int(_fi_b)] for _fi_b in range(int(n))]) for _fi_a in range(int(n))])
        new_adj[_physika_index(u), _physika_index(v)] = w
        new_adj[_physika_index(v), _physika_index(u)] = w
        self.adjacency = new_adj

    def add_edge(self, u, v):
        this = self
        self.add_weighted_edge(u, v, 1.0)

    def grow_adjacency(self, new_n):
        this = self
        n = int(self.adjacency.shape[0])
        old = self.adjacency
        result = torch.stack([torch.stack([((a + b) * 0.0) for _fi_b, b in _loop_range(0, int(new_n))]) for _fi_a, a in _loop_range(0, int(new_n))])
        for a in range(int(0), int(n)):
            for b in range(int(0), int(n)):
                result[int(a), int(b)] = old[int(a), int(b)]
        return result

    def add_vertex(self, new_n):
        this = self
        self.adjacency = self.grow_adjacency(new_n)

# === Program ===
n0 = 3
g = empty_graph(n0)
print(g.num_vertices())
print(g.add_edge(0, 1))
print(g.add_edge(1, 2))
print(g.neighbors(1))
print(g.degree(1.0))
print(g.has_edge(0, 2))
n3 = 4
print(g.add_vertex(n3))
print(g.add_edge(2, 3))
print(g.degree(3.0))
wg = empty_graph(3)
print(wg.add_weighted_edge(0, 1, 2.0))
print(wg.add_weighted_edge(1, 2, 3.0))
s0 = torch.tensor(1.0, requires_grad=True)
print(wg.sq_degree_sum(s0))
print(compute_grad(wg.sq_degree_sum(s0), s0))