import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import _math_tensor
from physika.runtime import atan2
from physika.runtime import compute_grad
from physika.runtime import _physika_index

# === Functions ===
def zero_array(length):
    values = torch.stack([(index * 0.0) for _fi_index in range(int(length)) for index in [torch.tensor(float(_fi_index), device=DEVICE)]])
    return values

def morse_model_potential(dissociation_eV, α_inverse_angstrom, equilibrium_angstrom):
    model_potential = zero_array(N_reference_points)
    for reference_index in range(int(0), int(N_reference_points)):
        model_potential[int(reference_index)] = (dissociation_eV * ((1.0 - torch.exp(_math_tensor(((-α_inverse_angstrom) * (reference_bond_distance_angstrom[int(reference_index)] - equilibrium_angstrom))))) ** 2))
    return model_potential

def morse_parameter_loss(dissociation_eV, α_inverse_angstrom, equilibrium_angstrom):
    predicted = morse_model_potential(dissociation_eV, α_inverse_angstrom, equilibrium_angstrom)
    total_loss = 0.0
    error = 0.0
    for reference_index in range(int(0), int(N_reference_points)):
        error = (predicted[int(reference_index)] - reference_potential_eV[int(reference_index)])
        total_loss = (total_loss + (error ** 2))
    return (total_loss / (N_reference_points * 1.0))

def loss_with_respect_to_dissociation(dissociation_eV):
    return morse_parameter_loss(dissociation_eV, learned_α_inverse_angstrom, learned_equilibrium_distance_angstrom)

def loss_with_respect_to_α(α_inverse_angstrom):
    return morse_parameter_loss(learned_dissociation_energy_eV, α_inverse_angstrom, learned_equilibrium_distance_angstrom)

def loss_with_respect_to_equilibrium(equilibrium_angstrom):
    return morse_parameter_loss(learned_dissociation_energy_eV, learned_α_inverse_angstrom, equilibrium_angstrom)

def adam(parameter, gradient_value, first_moment, second_moment, step, learning_rate):
    β_1 = 0.9
    β_2 = 0.999
    ε = 1e-08
    new_first_moment = ((β_1 * first_moment) + ((1.0 - β_1) * gradient_value))
    new_second_moment = ((β_2 * second_moment) + ((1.0 - β_2) * (gradient_value ** 2)))
    corrected_first_moment = (new_first_moment / (1.0 - (β_1 ** step)))
    corrected_second_moment = (new_second_moment / (1.0 - (β_2 ** step)))
    new_parameter = (parameter - ((learning_rate * corrected_first_moment) / (torch.sqrt(_math_tensor(corrected_second_moment)) + ε)))
    return torch.stack([torch.as_tensor(new_parameter), torch.as_tensor(new_first_moment), torch.as_tensor(new_second_moment), torch.as_tensor((step + 1.0))])

def zero_matrix(rows, columns):
    values = torch.stack([torch.stack([((index + column_index) * 0.0) for _fi_column_index in range(int(columns)) for column_index in [torch.tensor(float(_fi_column_index), device=DEVICE)]]) for _fi_index in range(int(rows)) for index in [torch.tensor(float(_fi_index), device=DEVICE)]])
    return values

def linspace(start, end, number):
    values = zero_array(number)
    spacing = ((end - start) / (number - 1))
    for index in range(int(0), int(number)):
        values[int(index)] = (start + (index * spacing))
    return values

def integrate(values, grid_spacing, number):
    integral = 0.0
    for index in range(int(0), int(number)):
        integral = (integral + (values[int(index)] * grid_spacing))
    return integral

def dot_product(first, second, number):
    value = 0.0
    for index in range(int(0), int(number)):
        value = (value + (first[int(index)] * second[int(index)]))
    return value

def normalize_vector(values, number):
    result = zero_array(number)
    norm = torch.sqrt(_math_tensor(dot_product(values, values, number)))
    for index in range(int(0), int(number)):
        result[int(index)] = (values[int(index)] / norm)
    return result

def apply_hamiltonian(wavefunction, potential, kinetic_coefficient, number):
    result = zero_array(number)
    result[int(0)] = ((((2.0 * kinetic_coefficient) + potential[int(0)]) * wavefunction[int(0)]) - (kinetic_coefficient * wavefunction[int(1)]))
    for index in range(int(1), int((number - 1))):
        result[int(index)] = ((((-kinetic_coefficient) * wavefunction[_physika_index((index - 1))]) + (((2.0 * kinetic_coefficient) + potential[int(index)]) * wavefunction[int(index)])) - (kinetic_coefficient * wavefunction[_physika_index((index + 1))]))
    result[_physika_index((number - 1))] = (((-kinetic_coefficient) * wavefunction[_physika_index((number - 2))]) + (((2.0 * kinetic_coefficient) + potential[_physika_index((number - 1))]) * wavefunction[_physika_index((number - 1))]))
    return result

def jacobi_diagonalize():
    jacobi_not_converged = 0
    jacobi_converged = 1
    jacobi_converged_local = jacobi_not_converged
    for index in range(int(0), int(Krylov_dimension)):
        Ritz_vectors[int(index), int(index)] = 1.0
        for column_index in range(int(0), int(Krylov_dimension)):
            projected_work_matrix[int(index), int(column_index)] = projected_hamiltonian[int(index), int(column_index)]
    for rotation in range(int(0), int(jacobi_maximum_rotations)):
        jacobi_p = 0
        jacobi_q = 1
        jacobi_largest = torch.abs(_math_tensor(projected_work_matrix[int(0), int(1)]))
        for index in range(int(0), int(Krylov_dimension)):
            for column_index in range(int((index + 1)), int(Krylov_dimension)):
                if torch.abs(_math_tensor(projected_work_matrix[int(index), int(column_index)])) > jacobi_largest:
                    jacobi_largest = torch.abs(_math_tensor(projected_work_matrix[int(index), int(column_index)]))
                    jacobi_p = index
                    jacobi_q = column_index
        if jacobi_converged_local == jacobi_not_converged:
            if jacobi_largest <= jacobi_tolerance:
                jacobi_converged_local = jacobi_converged
        if jacobi_largest > jacobi_tolerance:
            jacobi_angle = (0.5 * atan2((2.0 * projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_q)]), (projected_work_matrix[_physika_index(jacobi_q), _physika_index(jacobi_q)] - projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_p)])))
            jacobi_cosine = torch.cos(_math_tensor(jacobi_angle))
            jacobi_sine = torch.sin(_math_tensor(jacobi_angle))
            jacobi_app = (projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_p)] + 0.0)
            jacobi_aqq = (projected_work_matrix[_physika_index(jacobi_q), _physika_index(jacobi_q)] + 0.0)
            jacobi_apq = (projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_q)] + 0.0)
            for basis_index in range(int(0), int(Krylov_dimension)):
                if basis_index != jacobi_p:
                    if basis_index != jacobi_q:
                        jacobi_akp = (projected_work_matrix[int(basis_index), _physika_index(jacobi_p)] + 0.0)
                        jacobi_akq = (projected_work_matrix[int(basis_index), _physika_index(jacobi_q)] + 0.0)
                        projected_work_matrix[int(basis_index), _physika_index(jacobi_p)] = ((jacobi_cosine * jacobi_akp) - (jacobi_sine * jacobi_akq))
                        projected_work_matrix[_physika_index(jacobi_p), int(basis_index)] = projected_work_matrix[int(basis_index), _physika_index(jacobi_p)]
                        projected_work_matrix[int(basis_index), _physika_index(jacobi_q)] = ((jacobi_sine * jacobi_akp) + (jacobi_cosine * jacobi_akq))
                        projected_work_matrix[_physika_index(jacobi_q), int(basis_index)] = projected_work_matrix[int(basis_index), _physika_index(jacobi_q)]
            projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_p)] = ((((jacobi_cosine * jacobi_cosine) * jacobi_app) - (((2.0 * jacobi_sine) * jacobi_cosine) * jacobi_apq)) + ((jacobi_sine * jacobi_sine) * jacobi_aqq))
            projected_work_matrix[_physika_index(jacobi_q), _physika_index(jacobi_q)] = ((((jacobi_sine * jacobi_sine) * jacobi_app) + (((2.0 * jacobi_sine) * jacobi_cosine) * jacobi_apq)) + ((jacobi_cosine * jacobi_cosine) * jacobi_aqq))
            projected_work_matrix[_physika_index(jacobi_p), _physika_index(jacobi_q)] = 0.0
            projected_work_matrix[_physika_index(jacobi_q), _physika_index(jacobi_p)] = 0.0
            for basis_index in range(int(0), int(Krylov_dimension)):
                jacobi_vkp = (Ritz_vectors[int(basis_index), _physika_index(jacobi_p)] + 0.0)
                jacobi_vkq = (Ritz_vectors[int(basis_index), _physika_index(jacobi_q)] + 0.0)
                Ritz_vectors[int(basis_index), _physika_index(jacobi_p)] = ((jacobi_cosine * jacobi_vkp) - (jacobi_sine * jacobi_vkq))
                Ritz_vectors[int(basis_index), _physika_index(jacobi_q)] = ((jacobi_sine * jacobi_vkp) + (jacobi_cosine * jacobi_vkq))
    for index in range(int(0), int(Krylov_dimension)):
        Ritz_values[int(index)] = projected_work_matrix[int(index), int(index)]
    for index in range(int(0), int((Krylov_dimension - 1))):
        jacobi_minimum = index
        for column_index in range(int((index + 1)), int(Krylov_dimension)):
            if Ritz_values[int(column_index)] < Ritz_values[_physika_index(jacobi_minimum)]:
                jacobi_minimum = column_index
        if jacobi_minimum != index:
            jacobi_temporary_value = (Ritz_values[int(index)] + 0.0)
            Ritz_values[int(index)] = Ritz_values[_physika_index(jacobi_minimum)]
            Ritz_values[_physika_index(jacobi_minimum)] = jacobi_temporary_value
            for basis_index in range(int(0), int(Krylov_dimension)):
                jacobi_temporary_vector = (Ritz_vectors[int(basis_index), int(index)] + 0.0)
                Ritz_vectors[int(basis_index), int(index)] = Ritz_vectors[int(basis_index), _physika_index(jacobi_minimum)]
                Ritz_vectors[int(basis_index), _physika_index(jacobi_minimum)] = jacobi_temporary_vector
    return jacobi_converged_local

# === Program ===
atomic_mass_unit = 1.6605390666e-27
ℏ = 1.054571817e-34
planck_constant = 6.62607015e-34
speed_of_light_cm = 29979245800.0
electron_volt = 1.602176634e-19
inverse_angstrom_to_inverse_meter = 10000000000.0
mass_H_u = 1.00784
mass_Cl_u = 35.45
mass_H = (mass_H_u * atomic_mass_unit)
mass_Cl = (mass_Cl_u * atomic_mass_unit)
μ_HCl = ((mass_H * mass_Cl) / (mass_H + mass_Cl))
N_reference_points = 13
reference_bond_distance_angstrom = torch.tensor([1.1, 1.2746, 1.6, 2.15, 2.65, 3.2, 3.75, 3.95, 4.25, 4.55, 4.8, 5.0, 5.3], device=DEVICE)
reference_potential_eV = torch.tensor([0.68888, 0.0, 0.97847, 3.22469, 4.2397, 4.54743, 4.60134, 4.60678, 4.61086, 4.61274, 4.61355, 4.61396, 4.61434], device=DEVICE)
learned_dissociation_energy_eV = torch.tensor(3.5, requires_grad=True)
learned_α_inverse_angstrom = torch.tensor(1.5, requires_grad=True)
learned_equilibrium_distance_angstrom = torch.tensor(1.35, requires_grad=True)
dissociation_first_moment = 0.0
dissociation_second_moment = 0.0
α_first_moment = 0.0
α_second_moment = 0.0
equilibrium_first_moment = 0.0
equilibrium_second_moment = 0.0
optimizer_step = 1.0
learning_rate_dissociation = 0.005
learning_rate_α = 0.001
learning_rate_equilibrium = 0.0005
learning_epochs = 1
dissociation_gradient = 0.0
α_gradient = 0.0
equilibrium_gradient = 0.0
dissociation_adam_result = torch.stack([torch.as_tensor(learned_dissociation_energy_eV), torch.as_tensor(0.0), torch.as_tensor(0.0), torch.as_tensor(optimizer_step)])
α_adam_result = torch.stack([torch.as_tensor(learned_α_inverse_angstrom), torch.as_tensor(0.0), torch.as_tensor(0.0), torch.as_tensor(optimizer_step)])
equilibrium_adam_result = torch.stack([torch.as_tensor(learned_equilibrium_distance_angstrom), torch.as_tensor(0.0), torch.as_tensor(0.0), torch.as_tensor(optimizer_step)])
loss_history = zero_array(learning_epochs)
for epoch in range(int(0), int(learning_epochs)):
    dissociation_gradient = compute_grad(loss_with_respect_to_dissociation, learned_dissociation_energy_eV)
    α_gradient = compute_grad(loss_with_respect_to_α, learned_α_inverse_angstrom)
    equilibrium_gradient = compute_grad(loss_with_respect_to_equilibrium, learned_equilibrium_distance_angstrom)
    dissociation_adam_result = adam(learned_dissociation_energy_eV, dissociation_gradient, dissociation_first_moment, dissociation_second_moment, optimizer_step, learning_rate_dissociation)
    α_adam_result = adam(learned_α_inverse_angstrom, α_gradient, α_first_moment, α_second_moment, optimizer_step, learning_rate_α)
    equilibrium_adam_result = adam(learned_equilibrium_distance_angstrom, equilibrium_gradient, equilibrium_first_moment, equilibrium_second_moment, optimizer_step, learning_rate_equilibrium)
    learned_dissociation_energy_eV = dissociation_adam_result[int(0)]
    dissociation_first_moment = dissociation_adam_result[int(1)]
    dissociation_second_moment = dissociation_adam_result[int(2)]
    learned_α_inverse_angstrom = α_adam_result[int(0)]
    α_first_moment = α_adam_result[int(1)]
    α_second_moment = α_adam_result[int(2)]
    learned_equilibrium_distance_angstrom = equilibrium_adam_result[int(0)]
    equilibrium_first_moment = equilibrium_adam_result[int(1)]
    equilibrium_second_moment = equilibrium_adam_result[int(2)]
    loss_history[_physika_index(epoch)] = morse_parameter_loss(learned_dissociation_energy_eV, learned_α_inverse_angstrom, learned_equilibrium_distance_angstrom)
    optimizer_step = (optimizer_step + 1.0)
final_learning_loss = morse_parameter_loss(learned_dissociation_energy_eV, learned_α_inverse_angstrom, learned_equilibrium_distance_angstrom)
learned_reference_potential_eV = morse_model_potential(learned_dissociation_energy_eV, learned_α_inverse_angstrom, learned_equilibrium_distance_angstrom)
dissociation_energy_eV = learned_dissociation_energy_eV
dissociation_energy_J = (dissociation_energy_eV * electron_volt)
equilibrium_distance = (learned_equilibrium_distance_angstrom * 1e-10)
morse_α = (learned_α_inverse_angstrom * inverse_angstrom_to_inverse_meter)
N_grid = 100
N_levels = 2
block_size = 2
Krylov_dimension = 40
r_min = 5e-11
r_max = 2e-10
grid_spacing = ((r_max - r_min) / (N_grid + 1))
r_start = (r_min + grid_spacing)
r_end = (r_max - grid_spacing)
bond_distance = linspace(r_start, r_end, N_grid)
distance_from_equilibrium = (bond_distance - equilibrium_distance)
morse_exponential = torch.exp(_math_tensor(((-morse_α) * distance_from_equilibrium)))
morse_difference = (1.0 - morse_exponential)
potential_J = ((dissociation_energy_J * morse_difference) * morse_difference)
potential_eV = (potential_J / electron_volt)
kinetic_coefficient_J = ((ℏ / grid_spacing) * (ℏ / ((2.0 * μ_HCl) * grid_spacing)))
kinetic_coefficient_eV = (kinetic_coefficient_J / electron_volt)
trial_width = 2e-11
gaussian_argument = (distance_from_equilibrium / trial_width)
gaussian_envelope = torch.exp(_math_tensor(((-gaussian_argument) * gaussian_argument)))
Krylov_basis = zero_matrix(Krylov_dimension, N_grid)
H_Krylov = zero_matrix(Krylov_dimension, N_grid)
projected_hamiltonian = zero_matrix(Krylov_dimension, Krylov_dimension)
projected_work_matrix = zero_matrix(Krylov_dimension, Krylov_dimension)
Ritz_vectors = zero_matrix(Krylov_dimension, Krylov_dimension)
Ritz_values = zero_array(Krylov_dimension)
jacobi_tolerance = 1e-07
jacobi_maximum_rotations = 1
jacobi_p = 0
jacobi_q = 1
candidate = zero_array(N_grid)
overlap = 0.0
candidate_norm = 0.0
for index in range(int(0), int(N_grid)):
    Krylov_basis[int(0), _physika_index(index)] = gaussian_envelope[int(index)]
Krylov_basis[int(0)] = normalize_vector(Krylov_basis[int(0)], N_grid)
for q_index in range(int(1), int(Krylov_dimension)):
    if q_index < block_size:
        for index in range(int(0), int(N_grid)):
            candidate[_physika_index(index)] = (gaussian_argument[int(index)] * Krylov_basis[_physika_index((q_index - 1)), int(index)])
    else:
        candidate = apply_hamiltonian(Krylov_basis[_physika_index((q_index - block_size))], potential_eV, kinetic_coefficient_eV, N_grid)
    for orthogonalization_pass in range(int(0), int(2)):
        for lower in range(int(0), int(q_index)):
            overlap = dot_product(Krylov_basis[int(lower)], candidate, N_grid)
            for index in range(int(0), int(N_grid)):
                candidate[_physika_index(index)] = (candidate[int(index)] - (overlap * Krylov_basis[int(lower), int(index)]))
    candidate_norm = torch.sqrt(_math_tensor(dot_product(candidate, candidate, N_grid)))
    for index in range(int(0), int(N_grid)):
        Krylov_basis[_physika_index(q_index), _physika_index(index)] = (candidate[int(index)] / candidate_norm)
for q_index in range(int(0), int(Krylov_dimension)):
    H_Krylov[_physika_index(q_index)] = apply_hamiltonian(Krylov_basis[int(q_index)], potential_eV, kinetic_coefficient_eV, N_grid)
for row in range(int(0), int(Krylov_dimension)):
    for column in range(int(row), int(Krylov_dimension)):
        projected_hamiltonian[_physika_index(row), _physika_index(column)] = dot_product(Krylov_basis[int(row)], H_Krylov[int(column)], N_grid)
        projected_hamiltonian[_physika_index(column), _physika_index(row)] = projected_hamiltonian[int(row), int(column)]
print(jacobi_diagonalize())
vibrational_energies_eV = zero_array(N_levels)
ψ_raw = zero_matrix(N_levels, N_grid)
for n in range(int(0), int(N_levels)):
    vibrational_energies_eV[_physika_index(n)] = Ritz_values[int(n)]
    for index in range(int(0), int(N_grid)):
        for q_index in range(int(0), int(Krylov_dimension)):
            ψ_raw[_physika_index(n), _physika_index(index)] = (ψ_raw[int(n), int(index)] + (Krylov_basis[int(q_index), int(index)] * Ritz_vectors[int(q_index), int(n)]))
    ψ_raw[_physika_index(n)] = normalize_vector(ψ_raw[int(n)], N_grid)
normalization_factor = zero_array(N_levels)
ψ = zero_matrix(N_levels, N_grid)
for n in range(int(0), int(N_levels)):
    normalization_factor[_physika_index(n)] = torch.sqrt(_math_tensor(integrate((ψ_raw[int(n)] * ψ_raw[int(n)]), grid_spacing, N_grid)))
    for index in range(int(0), int(N_grid)):
        ψ[_physika_index(n), _physika_index(index)] = (ψ_raw[int(n), int(index)] / normalization_factor[int(n)])
transition_eV = (vibrational_energies_eV[int(1)] - vibrational_energies_eV[int(0)])
transition_J = (transition_eV * electron_volt)
wavenumber = (transition_J / (planck_constant * speed_of_light_cm))
wavelength_micrometer = (10000.0 / wavenumber)
print(print(learned_dissociation_energy_eV))
print(print(learned_α_inverse_angstrom))
print(print(learned_equilibrium_distance_angstrom))
print(print(final_learning_loss))
print(print(vibrational_energies_eV[int(0)]))
print(print(vibrational_energies_eV[int(1)]))
print(print(transition_eV))
print(print(wavenumber))
print(print(wavelength_micrometer))