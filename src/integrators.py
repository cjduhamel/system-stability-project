from abc import ABC, abstractmethod
from collections.abc import Callable
import numpy as np

class Integrator(ABC):
    
    @abstractmethod
    def step(self, func : Callable[[float, np.ndarray], np.ndarray], y_i : np.ndarray, t_i : float, dt : float) -> np.ndarray:
        """
        Perform a single integration step using the specified method.
        """
        pass

class RK4Integrator(Integrator):

    def step(self, func, y_i, t_i, dt):
        k1 = func(t_i, y_i)
        k2 = func(t_i + dt / 2, y_i + dt / 2 * k1)
        k3 = func(t_i + dt / 2, y_i + dt / 2 * k2)
        k4 = func(t_i + dt, y_i + dt * k3)
        
        return y_i + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

class EulerIntegrator(Integrator):

    def step(self, func, y_i, t_i, dt):
        return y_i + dt * func(t_i, y_i)

class VelocityVerletIntegrator(Integrator):

    def step(self, func, y_i, t_i, dt):
        # Assuming y_i is a numpy array where the first half are positions and the second half are velocities
        n = y_i.shape[-1] // 2
        positions = y_i[..., :n]
        velocities = y_i[..., n:]

        # Compute acceleration based on current state
        accelerations = func(t_i, y_i)[..., n:]

        # Update positions
        new_positions = positions + velocities * dt + 0.5 * accelerations * dt**2

        # Compute new accelerations based on updated positions
        new_accelerations = func(t_i + dt, np.concatenate((new_positions, velocities), axis=-1))[..., n:]

        # Update velocities
        new_velocities = velocities + 0.5 * (accelerations + new_accelerations) * dt

        return np.concatenate((new_positions, new_velocities), axis=-1)
