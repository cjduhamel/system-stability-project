import numpy as np
from abc import ABC, abstractmethod


class DisturbanceModel(ABC):
    @abstractmethod
    def get_disturbance(self, t):
        """
        Get the disturbance torque at time t.

        :param t: Current time.

        :return: Disturbance torque.
        """
        pass


class GaussianDisturbance(DisturbanceModel):
    def __init__(self, mean=0.0, std_dev=1.0):
        """
        Initialize the Gaussian disturbance model.

        :param mean: Mean of the Gaussian distribution.
        :param std_dev: Standard deviation of the Gaussian distribution.
        """
        self.mean = mean
        self.std_dev = std_dev
        
    def get_disturbance(self, t):
        """
        Get the disturbance torque at time t, sampled from a Gaussian distribution.

        :param t: Current time.

        :return: Disturbance torque.
        """
        return np.random.normal(self.mean, self.std_dev)