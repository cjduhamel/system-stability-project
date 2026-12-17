import numpy as np
from abc import ABC, abstractmethod

from src.integrators import Integrator, RK4Integrator, EulerIntegrator, VelocityVerletIntegrator
from src.controllers.pid import PIDController, Controller

class Simulator():
    def __init__(self, initial_conditions, plant, controller, disturbance_model = None, dt=0.01):
        """
        Initialize the Simulator with a plant and a controller.

        :param plant: An instance of the SingleAxisPlant class.
        :param controller: An instance of the Controller class.
        :param dt: Time step for the simulation.
        """
        self.initial_conditions = initial_conditions
        self.plant = plant
        self.controller = controller
        self.dt = dt
        self.plant.dt = dt
        self.controller.dt = dt
        self.disturbance_model = disturbance_model


        #initialize time and state history
        self.time_history = [0.0]  # Initialize time history with the initial time
        self.state_history = np.expand_dims(self.plant.state, axis=0)  # Initialize state history with the initial state (shape (1, state_vars) for single instance or (1, batch_size, state_vars) for batch processing)

        #initialize control and disturbance history
        self.control_history = np.empty((0,) + self.plant.state.shape[:-1])
        self.disturbance_history = np.empty((0,) + self.plant.state.shape[:-1])

    def run(self, t_final, disturbance_torques=0.0):
        """
        Run the simulation for a specified duration.

        State -> Controller -> Plant -> State
                                 ^
                    Disturbance  |

        :param t_final: Final time for the simulation.
        :param disturbance_torques: Disturbance torques to be applied during the simulation. Can be a scalar or a numpy array for batch processing.
        """

        num_steps = int(t_final / self.dt)

        current_state = self.plant.state

        start_time = self.time_history[-1]
        for step in range(num_steps):
            current_time = start_time + step * self.dt

            # Get the current state of the plant
            current_state = self.plant.get_state()

            # Pass the state through the controller and the disturbance model to get the control input and disturbance torque
            control_torques = self.controller.compute_control(current_state, current_time)
            if self.disturbance_model:
                disturbance_torques = self.disturbance_model.get_disturbance(current_time)

            # Update the plant state based on the control and disturbance torques
            updated_state = self.plant.step(current_time, control_torques, disturbance_torques)

            # Append the updated state and current time to the history
            self.state_history = np.concatenate((self.state_history, np.expand_dims(updated_state, axis=0)), axis=0)
            self.time_history.append(current_time + self.dt)

            #Append the control and disturbance torques to their respective histories
            self.control_history = np.concatenate((self.control_history, np.expand_dims(np.broadcast_to(control_torques, self.plant.state.shape[:-1]), axis=0)), axis=0)
            self.disturbance_history = np.concatenate((self.disturbance_history, np.expand_dims(np.broadcast_to(disturbance_torques, self.plant.state.shape[:-1]), axis=0)), axis=0)

        # Return the time history and state history as numpy arrays
        return np.array(self.time_history), self.state_history

    def get_control_history(self):
        """
        Get the input times and control torque history as numpy arrays.
        """
        #Each input is applied at the start of a step, so exclude the final state time
        return np.array(self.time_history[:-1]), self.control_history

    def get_disturbance_history(self):
        """
        Get the input times and disturbance torque history as numpy arrays.
        """
        #Include disturbance torques from either the model or the run argument
        return np.array(self.time_history[:-1]), self.disturbance_history
