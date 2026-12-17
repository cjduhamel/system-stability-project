import numpy as np
from abc import ABC, abstractmethod

from src.integrators import Integrator

class SingleAxisPlant:
    def __init__(self, integrator : Integrator, init_roll_angle=0., init_roll_rate=0.0, moment_of_inertia=1.0, dt=0.01):
        """
        Initialize the SingleAxisPlant with initial roll angles, roll rates, and moments of intertia.

        :param init_roll_angle: Initial roll angle(s) in radians. Can be a scalar or a numpy array for batch processing.
        :param init_roll_rate: Initial roll rate(s) in radians per second. Can be a scalar or a numpy array for batch processing.

        :param moment_of_inertia: Moment of inertia of the plant. Can be a scalar or a numpy array for batch processing. If a scalar is provided, it will be broadcasted to match the shape of the initial conditions.
        :param dt: Time step for the simulation, same batch rules apply as above
        """
        self.state = np.stack(np.broadcast_arrays(init_roll_angle, init_roll_rate), axis=-1).astype(float)  # Shape (state_vars,) for single instance or (batch_size, state_vars) for batch processing
        self.moment_of_inertia = moment_of_inertia #scalar for uniform moment of inertia or array for individual moments of inertia for each run

        # Set the integrator and time step
        self.integrator = integrator
        self.dt = dt


    def dynamics(self, t, state, control_torques, disturbance_torques=0.0):
        """
        Compute the dynamics of the single-axis plant.
        state: [theta, omega]
        torque: control input (torque applied)
        Returns the derivative of the state.
        """

        theta = state[..., 0]  # Roll angle
        omega = state[..., 1]  # Roll rate

        # Compute the derivative of the state
        dtheta_dt = omega

        # (u + d) / J, where u is the control torque, d is the disturbance torque, and J is the moment of inertia
        domega_dt = (control_torques + disturbance_torques) / self.moment_of_inertia

        # Return the derivatives as a numpy array
        return np.stack(np.broadcast_arrays(dtheta_dt, domega_dt), axis=-1) #shape (state_vars,) for single instance or (batch_size, state_vars) for batch processing

    def step(self, t, control_torques, disturbance_torques=0.0):
        """
        Update the state of the plant based on the control torques and disturbance torques.
        Uses the specified integrator to perform the integration step.
        """
        # Define a lambda function to pass the control and disturbance torques to the dynamics function
        dynamics_func = lambda t, state: self.dynamics(t, state, control_torques, disturbance_torques)

        # Perform the integration step using the specified integrator
        self.state = self.integrator.step(dynamics_func, self.state, t, self.dt)

        # Return the updated state
        return self.state

    def get_state(self):
        """
        Get the current state of the plant.
        Returns a numpy array of shape (state_vars,) for single instance or (batch_size, state_vars) for batch processing.
        """
        return self.state

    



