from attrs import field, define, validators

from h2integrate.core.utilities import merge_shared_inputs
from h2integrate.core.supported_models import register
from h2integrate.converters.data_center.data_center_baseclass import (
    DataCenterCostBaseClass,
    DataCenterCostBaseConfig,
)


@define(kw_only=True)
class DataCenterCostModelConfig(DataCenterCostBaseConfig):
    """
    Configuration class for the DataCenterCostModel.

    See :class:`~h2integrate.converters.data_center.data_center_baseclass.DataCenterCostBaseConfig`
    for the inherited capacity, CapEx, and fixed OpEx attributes.

    Attributes:
        variable_opex_per_mwh (float | int): Variable operating expenses per unit of compute
            load in USD/(MW*h). Do not include electricity or water costs that are already
            charged by the technologies supplying them.
    """

    variable_opex_per_mwh: float | int = field(validator=validators.ge(0))


@register
class DataCenterCostModel(DataCenterCostBaseClass):
    """
    Cost model for data centers.

    Cost components:

    1. CapEx: ``capex_per_mw`` * ``system_capacity_mw``
    2. Fixed OpEx: ``fixed_opex_per_mw_per_year`` * ``system_capacity_mw``
    3. Variable OpEx: ``variable_opex_per_mwh`` * annual compute load served
    """

    def setup(self):
        self.config = DataCenterCostModelConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "cost"),
            additional_cls_name=self.__class__.__name__,
        )
        super().setup()

        self.add_input(
            "annual_compute_load_produced",
            val=0.0,
            shape=self.plant_life,
            units="MW*h/year",
            desc="Annual compute load served, from the performance model",
        )
        self.add_input(
            "variable_opex",
            val=self.config.variable_opex_per_mwh,
            units="USD/(MW*h)",
            desc="Variable operating expenses per unit of compute load",
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        """Compute the capital, fixed operating, and variable operating costs."""
        super().compute(inputs, outputs, discrete_inputs, discrete_outputs)
        outputs["VarOpEx"] = inputs["variable_opex"] * inputs["annual_compute_load_produced"]
