import numpy as np
from attrs import field, define, validators

from h2integrate.core.utilities import BaseConfig
from h2integrate.core.model_baseclass import (
    CostModelBaseClass,
    CostModelBaseConfig,
    PerformanceModelBaseClass,
)


@define(kw_only=True)
class DataCenterPerformanceBaseConfig(BaseConfig):
    """Configuration shared by the data center performance models.

    Attributes:
        system_capacity_mw (float): Maximum compute (IT) capacity of the data center in MW.
        demand_profile_mw (int | float | list): Compute load demand in MW. Either a scalar for
            a constant demand or a list with one value per timestep.
    """

    system_capacity_mw: float = field(validator=validators.gt(0))
    demand_profile_mw: int | float | list = field()


class DataCenterPerformanceBaseClass(PerformanceModelBaseClass):
    """Base class for the data center performance models.

    The compute load is limited by the demand, the data center capacity, and the electricity
    and water available at each timestep. Subclasses set ``self.config`` before calling
    ``super().setup()`` and call :meth:`compute_feedstock_limited_load` from ``compute()``.
    """

    _time_step_bounds = (
        3600,
        3600,
    )  # (min, max) time step lengths (in seconds) compatible with this model

    _control_classifier = "fixed"

    def initialize(self):
        super().initialize()
        self.commodity = "compute_load"
        self.commodity_rate_units = "MW"
        self.commodity_amount_units = "MW*h"

    def setup(self):
        super().setup()

        self.add_input(
            f"{self.commodity}_demand",
            val=self.config.demand_profile_mw,
            shape=self.n_timesteps,
            units=self.commodity_rate_units,
            desc="Data center compute load demand profile",
        )
        self.add_input(
            "system_capacity",
            val=self.config.system_capacity_mw,
            units=self.commodity_rate_units,
            desc="IT equipment rated capacity",
        )

        for feedstock, units in (("electricity", "MW"), ("water", "galUS/h")):
            self.add_input(
                f"{feedstock}_in",
                val=0.0,
                shape=self.n_timesteps,
                units=units,
                desc=f"Available {feedstock}",
            )
            self.add_output(
                f"{feedstock}_demand",
                val=0.0,
                shape=self.n_timesteps,
                units=units,
                desc=f"{feedstock.capitalize()} needed to meet the compute load demand",
            )
            self.add_output(
                f"{feedstock}_consumed",
                val=0.0,
                shape=self.n_timesteps,
                units=units,
                desc=f"{feedstock.capitalize()} consumed by the data center",
            )
            self.add_output(
                f"unmet_{feedstock}_demand",
                val=0.0,
                shape=self.n_timesteps,
                units=units,
                desc=f"{feedstock.capitalize()} demand that is not met by the supply",
            )

    def compute_feedstock_limited_load(
        self, inputs, outputs, electricity_per_load, water_per_load
    ) -> None:
        """Compute the compute load that can be served and the feedstocks it consumes.

        Args:
            inputs: OpenMDAO inputs of the component.
            outputs: OpenMDAO outputs of the component.
            electricity_per_load (float | np.ndarray): MW of electricity per MW of compute load.
            water_per_load (float | np.ndarray): galUS/h of water per MW of compute load.
        """
        system_capacity = inputs["system_capacity"]
        demanded_load = np.minimum(inputs[f"{self.commodity}_demand"], system_capacity)
        intensities = {"electricity": electricity_per_load, "water": water_per_load}

        compute_load = demanded_load
        for feedstock, intensity in intensities.items():
            available = inputs[f"{feedstock}_in"]
            demand = demanded_load * intensity
            # A feedstock that is not needed (e.g., zero WUE) cannot limit the compute load
            if np.all(intensity > 0):
                compute_load = np.minimum(compute_load, np.maximum(available, 0.0) / intensity)
            outputs[f"{feedstock}_demand"] = demand
            outputs[f"unmet_{feedstock}_demand"] = np.maximum(demand - available, 0.0)

        # Consumption follows the served load, so a shortage of one feedstock also reduces
        # the consumption of the other
        for feedstock, intensity in intensities.items():
            outputs[f"{feedstock}_consumed"] = compute_load * intensity

        outputs[f"{self.commodity}_out"] = compute_load

        total_produced = np.sum(compute_load) * (self.dt / 3600)
        max_production = system_capacity * len(compute_load) * (self.dt / 3600)
        outputs[f"total_{self.commodity}_produced"] = total_produced
        outputs[f"annual_{self.commodity}_produced"] = (
            total_produced / self.fraction_of_year_simulated
        )
        outputs[f"rated_{self.commodity}_production"] = system_capacity
        outputs["capacity_factor"] = total_produced / max_production if max_production > 0 else 0


@define(kw_only=True)
class DataCenterCostBaseConfig(CostModelBaseConfig):
    """Configuration shared by the data center cost models.

    Attributes:
        system_capacity_mw (float): Maximum compute (IT) capacity of the data center in MW.
        capex_per_mw (float | int): Capital cost per MW of IT equipment capacity in USD/MW.
        fixed_opex_per_mw_per_year (float | int): Fixed annual O&M per MW of IT equipment
            capacity in USD/(MW*year).
    """

    system_capacity_mw: float = field(validator=validators.gt(0))
    capex_per_mw: float | int = field(validator=validators.ge(0))
    fixed_opex_per_mw_per_year: float | int = field(validator=validators.ge(0))


class DataCenterCostBaseClass(CostModelBaseClass):
    """Base class for the data center cost models.

    Calculates CapEx and fixed OpEx from the IT equipment capacity. Electricity and water costs
    are not included here; they come from the technologies that supply them (e.g., a grid or
    feedstock model). Subclasses set ``self.config`` before calling ``super().setup()``.
    """

    _time_step_bounds = (
        3600,
        3600,
    )  # (min, max) time step lengths (in seconds) compatible with this model

    def setup(self):
        super().setup()

        self.add_input(
            "system_capacity",
            val=self.config.system_capacity_mw,
            units="MW",
            desc="IT equipment rated capacity",
        )
        self.add_input(
            "capex",
            val=self.config.capex_per_mw,
            units="USD/MW",
            desc="Capital cost of IT equipment capacity",
        )
        self.add_input(
            "fixed_opex",
            val=self.config.fixed_opex_per_mw_per_year,
            units="USD/(MW*year)",
            desc="Fixed annual O&M of IT equipment capacity",
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        """Compute the capital and fixed operating costs of the data center."""
        outputs["CapEx"] = inputs["capex"] * inputs["system_capacity"]
        outputs["OpEx"] = inputs["fixed_opex"] * inputs["system_capacity"]
