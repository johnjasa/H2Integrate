from attrs import field, define, validators

from h2integrate.core.utilities import merge_shared_inputs
from h2integrate.core.model_baseclass import CostModelBaseClass, CostModelBaseConfig
from h2integrate.core.supported_models import register


@define(kw_only=True)
class DataCenterCostModelConfig(CostModelBaseConfig):
    """
    Configuration class for the DataCenterCostModel.

    Attributes:
        system_capacity_mw (float): Maximum compute (IT) capacity of the data center in MW.
        capex_per_mw (float | int): Capital cost per MW of IT equipment capacity in USD/MW.
        fixed_opex_per_mw_per_year (float | int): Fixed annual O&M per MW of IT equipment
            capacity in USD/(MW*year).
        variable_opex_per_mwh (float | int, optional): Variable operating expenses per unit of
            compute load in USD/(MW*h). Do not include electricity or water costs that are
            already charged by the technologies supplying them. Defaults to 0.
    """

    system_capacity_mw: float = field(validator=validators.gt(0))
    capex_per_mw: float | int = field(validator=validators.ge(0))
    fixed_opex_per_mw_per_year: float | int = field(validator=validators.ge(0))
    variable_opex_per_mwh: float | int = field(default=0.0, validator=validators.ge(0))


@register
class DataCenterCostModel(CostModelBaseClass):
    """
    Cost model for data centers, used with either data center performance model.

    Cost components:

    1. CapEx: ``capex_per_mw`` * ``system_capacity_mw``
    2. Fixed OpEx: ``fixed_opex_per_mw_per_year`` * ``system_capacity_mw``
    3. Variable OpEx: ``variable_opex_per_mwh`` * annual compute load served

    Electricity and water costs are not included here; they come from the technologies that
    supply them (e.g., a grid or feedstock model).
    """

    _time_step_bounds = (
        3600,
        3600,
    )  # (min, max) time step lengths (in seconds) compatible with this model

    def setup(self):
        self.config = DataCenterCostModelConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "cost"),
            additional_cls_name=self.__class__.__name__,
        )
        super().setup()

        self.add_input(
            "system_capacity",
            val=self.config.system_capacity_mw,
            units="MW",
            desc="IT equipment rated capacity",
        )
        self.add_input(
            "annual_compute_load_produced",
            val=0.0,
            shape=self.plant_life,
            units="MW*h/year",
            desc="Annual compute load served, from the performance model",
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
        self.add_input(
            "variable_opex",
            val=self.config.variable_opex_per_mwh,
            units="USD/(MW*h)",
            desc="Variable operating expenses per unit of compute load",
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        """Compute the capital, fixed operating, and variable operating costs."""
        outputs["CapEx"] = inputs["capex"] * inputs["system_capacity"]
        outputs["OpEx"] = inputs["fixed_opex"] * inputs["system_capacity"]
        outputs["VarOpEx"] = inputs["variable_opex"] * inputs["annual_compute_load_produced"]
