import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad
from physika.runtime import phyk_tensor
from physika.runtime import phyk_math_arg
from physika.runtime import phyk_stack

# === Functions ===
def ke_wrt_vel(vel):
    particle2d = Particle2d(pos0, vel, 1.0)
    return particle2d.kinetic_energy()

def ke_vy(vy):
    p = Particle2d(pos0, phyk_stack([1.0, vy]), 2.0)
    return p.kinetic_energy()

def norm_sq_wrt_x(x):
    vec = Vec(x, 4.0)
    return vec.norm_sq()

# === Classes ===
class ExampleClass(nn.Module):
    def __init__(self, ):
        super().__init__()

    def class_method(self):
        this = self
        return 1

class ScalarClass(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = phyk_tensor(x).to(torch.get_default_dtype())

    def return_member_variable(self):
        this = self
        return self.x

class Vec(nn.Module):
    def __init__(self, x, y):
        super().__init__()
        self.x = phyk_tensor(x).to(torch.get_default_dtype())
        self.y = phyk_tensor(y).to(torch.get_default_dtype())

    def dot(self, other):
        this = self
        return ((self.x * other.x) + (self.y * other.y))

    def scale(self, s):
        this = self
        s = torch.as_tensor(s, device=DEVICE).to(torch.get_default_dtype())
        return Vec((self.x * s), (self.y * s))

    def norm_sq(self):
        this = self
        return ((self.x * self.x) + (self.y * self.y))

class Particle2d(nn.Module):
    def __init__(self, pos, vel, mass):
        super().__init__()
        self.pos = phyk_tensor(pos).to(torch.get_default_dtype())
        self.vel = phyk_tensor(vel).to(torch.get_default_dtype())
        self.mass = phyk_tensor(mass).to(torch.get_default_dtype())

    def kinetic_energy(self):
        this = self
        return ((0.5 * self.mass) * torch.sum(phyk_math_arg((self.vel * self.vel))))

    def step(self, force, dt):
        this = self
        force = torch.as_tensor(force, device=DEVICE).to(torch.get_default_dtype())
        dt = torch.as_tensor(dt, device=DEVICE).to(torch.get_default_dtype())
        acc = (force * (1.0 / self.mass))
        new_vel = (self.vel + (acc * dt))
        new_pos = (self.pos + (self.vel * dt))
        return Particle2d(new_pos, new_vel, self.mass)

class A(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = phyk_tensor(x).to(torch.get_default_dtype())

class B(nn.Module):
    def __init__(self, objA):
        super().__init__()
        self.add_module('objA', objA)

    def access_member(self):
        this = self
        self.objA.x = 2.0
        return self.objA.x

    def access_memeber_in_loop(self):
        this = self
        for i in range(int(0), int(1)):
            self.objA.x = 3.0
        return self.objA.x

# === Program ===
obj_example_class = ExampleClass().to(DEVICE)
print(obj_example_class.class_method())
obj_scalar_class = ScalarClass(3.0).to(DEVICE)
print(obj_scalar_class.return_member_variable())
a = Vec(3.0, 4.0).to(DEVICE)
b = Vec(1.0, 0.0).to(DEVICE)
print(a.x)
print(a.y)
dot_ab = a.dot(b)
print(dot_ab)
c = a.scale(4)
print(c.x)
print(c.y)
pos0 = torch.tensor([0.0, 10.0], device=DEVICE)
vel0 = torch.tensor([1.0, 0.0], device=DEVICE)
gravity = torch.tensor([0.0, (-9.81)], device=DEVICE)
p = Particle2d(pos0, vel0, 9.0)
ke0 = p.kinetic_energy()
print(ke0)
p1 = p.step(gravity, 0.5)
print(p1.pos)
p2 = p1.step(gravity, 0.5)
print(p2.pos)
v = phyk_tensor(torch.tensor([2.0, 3.4], device=DEVICE)).requires_grad_(True)
ke0_v = ke_wrt_vel(v)
print(ke0_v)
dKE_dv = compute_grad(lambda _dv: ke_wrt_vel(_dv), v)
print(dKE_dv)
vy0 = torch.tensor(3.0, device=DEVICE, requires_grad=True)
print(ke_vy(vy0))
print(compute_grad(lambda _dvy0: ke_vy(_dvy0), vy0))
x0 = torch.tensor(3.0, device=DEVICE, requires_grad=True)
print(norm_sq_wrt_x(x0))
print(compute_grad(lambda _dx0: norm_sq_wrt_x(_dx0), x0))
x1 = torch.tensor(5.0, device=DEVICE, requires_grad=True)
vec = Vec(x1, 4.0).to(DEVICE)
print(compute_grad(vec.norm_sq(), x1))
x1 = torch.tensor(5.0, device=DEVICE, requires_grad=True)
vec = Vec(x1, 4.0).to(DEVICE)
print(compute_grad(vec.x, x1))
obj_A = A(1.0).to(DEVICE)
obj_B = B(obj_A).to(DEVICE)
print(obj_B.access_member())
print(obj_B.access_memeber_in_loop())